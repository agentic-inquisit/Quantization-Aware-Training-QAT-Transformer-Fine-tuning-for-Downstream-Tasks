import torch
from torch.utils.data import DataLoader
from transformers import default_data_collator
from datasets import load_dataset
from tqdm import tqdm
import json
from pathlib import Path
import logging

from model import get_phi2_qat_model, convert_qat_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TrainingConfig:
    """Training hyperparameters."""
    # Data
    dataset_name = "wikitext"
    dataset_config = "wikitext-2-raw-v1"
    max_length = 512
    train_samples = 1000  # Limit for quick experimentation
    
    # Training
    num_epochs = 3
    batch_size = 2
    gradient_accumulation_steps = 4
    learning_rate = 1e-5
    weight_decay = 0.01
    warmup_steps = 100
    max_grad_norm = 1.0
    
    # Logging
    log_interval = 10
    save_interval = 100
    output_dir = Path("./qat_outputs")

    # Device
    mixed_precision = True
    autocast_dtype = torch.bfloat16


def prepare_dataset(config: TrainingConfig, tokenizer):
    """
    Load and prepare dataset for training.
    
    Args:
        config: TrainingConfig instance
        tokenizer: HuggingFace tokenizer
        
    Returns:
        DataLoader for training
    """
    logger.info(f"Loading dataset: {config.dataset_name}")
    
    # Load dataset
    dataset = load_dataset(
        config.dataset_name,
        config.dataset_config,
        split="train"
    )

    dataset = dataset.filter(lambda example: len(example["text"].strip()) > 0)

    # Limit samples for experimentation
    if config.train_samples:
        dataset = dataset.select(range(min(config.train_samples, len(dataset))))
    
    logger.info(f"Dataset size: {len(dataset)} samples")
    
    # Tokenization function
    def tokenize_function(examples):
        outputs = tokenizer(
            examples["text"],
            truncation=True,
            max_length=config.max_length,
            padding="max_length",
        )
        # For causal LM, labels are input_ids with padding masked out of the loss
        outputs["labels"] = [
            [tok if mask else -100 for tok, mask in zip(ids, attn)]
            for ids, attn in zip(outputs["input_ids"], outputs["attention_mask"])
        ]
        return outputs
    
    # Tokenize dataset
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
    )
    
    # Create dataloader
    dataloader = DataLoader(
        tokenized_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=default_data_collator,
    )
    
    return dataloader

def get_tracked_layers(model):
    """
    Return the first-transformer-layer linears whose weights are logged.

    Args:
        model: The QAT model

    Returns:
        dict: {log name: linear module}
    """
    layer_0 = model.model.layers[0]
    tracked = {}
    if hasattr(layer_0.mlp, 'fc1'):
        tracked['mlp_fc1'] = layer_0.mlp.fc1
    if hasattr(layer_0.self_attn, 'q_proj'):
        tracked['attn_q'] = layer_0.self_attn.q_proj
    return tracked


def log_layer_weights(model, step, output_dir):
    """
    Log weight distributions from key layers.

    Files are named by zero-padded global step so they sort chronologically.

    Args:
        model: The QAT model
        step: Current global (optimizer) step
        output_dir: Directory to save weight tensors
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    for name, module in get_tracked_layers(model).items():
        weights = module.weight.detach().float().cpu().flatten()
        torch.save(weights, output_dir / f"{name}_step{step:06d}.pt")


def compute_weight_statistics(model):
    """
    Compute basic statistics of the tracked weight distributions.

    Args:
        model: The QAT model

    Returns:
        dict: Statistics about weight distributions
    """
    stats = {}

    for name, module in get_tracked_layers(model).items():
        weights = module.weight.detach().float().cpu().flatten()
        stats[name] = {
            'mean': weights.mean().item(),
            'std': weights.std().item(),
            'min': weights.min().item(),
            'max': weights.max().item(),
        }

    return stats


def train_qat_model(
    model,
    tokenizer,
    train_config: TrainingConfig = None,
):
    """
    Main training loop for QAT.
    
    Args:
        model: QAT-prepared model
        tokenizer: Tokenizer
        train_config: TrainingConfig instance
    """
    if train_config is None:
        train_config = TrainingConfig()
    
    # Setup output directory
    train_config.output_dir.mkdir(exist_ok=True, parents=True)
    
    # Prepare dataset
    train_dataloader = prepare_dataset(train_config, tokenizer)
    
    # Setup optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    
    # Learning rate scheduler
    from transformers import get_linear_schedule_with_warmup
    total_steps = len(train_dataloader) * train_config.num_epochs // train_config.gradient_accumulation_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=train_config.warmup_steps,
        num_training_steps=total_steps,
    )
    
    # Training metrics
    metrics = {
        'losses': [],
        'weight_stats': [],
    }

    weight_log_dir = train_config.output_dir / "weight_logs"

    def snapshot(epoch):
        log_layer_weights(model, global_step, weight_log_dir)
        stats = compute_weight_statistics(model)
        stats['step'] = global_step
        stats['epoch'] = epoch
        metrics['weight_stats'].append(stats)

    logger.info("Starting QAT training...")
    logger.info(f"Total epochs: {train_config.num_epochs}")
    logger.info(f"Batches per epoch: {len(train_dataloader)}")
    logger.info(f"Gradient accumulation: {train_config.gradient_accumulation_steps}")
    logger.info(f"Total optimizer steps: {total_steps}")

    model.train()
    global_step = 0
    last_snapshot_step = None

    # Initial (pre-training) snapshot
    snapshot(epoch=0)
    last_snapshot_step = global_step

    for epoch in range(train_config.num_epochs):
        epoch_loss = 0.0
        accum_loss = 0.0
        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{train_config.num_epochs}")

        for step, batch in enumerate(progress_bar):
            # Move batch to device
            batch = {k: v.to(model.device) for k, v in batch.items()}

            # Forward pass (bf16 autocast over FP32 master weights)
            with torch.autocast(
                device_type="cuda",
                dtype=train_config.autocast_dtype,
                enabled=train_config.mixed_precision,
            ):
                outputs = model(**batch)

            raw_loss = outputs.loss.item()
            epoch_loss += raw_loss
            accum_loss += raw_loss

            # Backward pass
            loss = outputs.loss / train_config.gradient_accumulation_steps
            loss.backward()

            # Gradient accumulation
            if (step + 1) % train_config.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    train_config.max_grad_norm
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                current_loss = accum_loss / train_config.gradient_accumulation_steps
                accum_loss = 0.0

                # Logging
                if global_step % train_config.log_interval == 0:
                    current_lr = scheduler.get_last_lr()[0]
                    
                    metrics['losses'].append({
                        'epoch': epoch,
                        'step': global_step,
                        'loss': current_loss,
                        'lr': current_lr,
                    })
                    
                    progress_bar.set_postfix({
                        'loss': f"{current_loss:.4f}",
                        'lr': f"{current_lr:.2e}",
                    })
                
                # Save weights periodically
                if global_step % train_config.save_interval == 0:
                    snapshot(epoch)
                    last_snapshot_step = global_step

        # End of epoch logging
        avg_loss = epoch_loss / len(train_dataloader)
        logger.info(f"Epoch {epoch+1} completed. Average loss: {avg_loss:.4f}")

        # Save epoch weights (skip if a periodic snapshot was just taken)
        if last_snapshot_step != global_step:
            snapshot(epoch)
            last_snapshot_step = global_step
    
    # Save final metrics
    with open(train_config.output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    logger.info("Training completed!")
    
    return model, metrics


if __name__ == "__main__":
    # Load QAT model
    logger.info("Initializing QAT model...")
    model, tokenizer = get_phi2_qat_model()
    
    # Train
    trained_model, metrics = train_qat_model(model, tokenizer)
    
    # Convert to INT8-activation / INT4-weight linears and save
    converted_dir = TrainingConfig.output_dir / "final_model_converted"
    converted_dir.mkdir(exist_ok=True, parents=True)
    converted_model = convert_qat_model(trained_model)
    torch.save(converted_model.state_dict(), converted_dir / "model_8da4w.pt")
    tokenizer.save_pretrained(converted_dir)
    logger.info(f"Saved converted model to {converted_dir}")

    logger.info("All done!")