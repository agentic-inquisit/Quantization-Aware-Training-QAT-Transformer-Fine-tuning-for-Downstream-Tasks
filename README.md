# Quantization-Aware Training (QAT): Phi-2 Causal LM Fine-tuning

This project provides a complete pipeline to perform **Quantization-Aware Training (QAT)** on the **Microsoft Phi-2** model. The training task is causal language modelling on **WikiText-2** (`wikitext-2-raw-v1`); there is no task-specific (classification, QA, etc.) head. QAT simulates INT8 dynamic activations and INT4 grouped weights during training, so the model learns weights that lose less accuracy when they are actually quantized for edge hardware.

**Hardware:** Training keeps FP32 master weights with bf16 autocast. With AdamW, Phi-2 (2.7B parameters) needs roughly 45 GB+ of GPU memory; `device_map="auto"` can spread the model across several GPUs.

---

## 1. Project Structure

```text
Quantization-Aware-Training-QAT-Transformer-Fine-tuning-for-Downstream-Tasks/
├── model.py         # Phi-2 configuration and QAT preparation
├── train.py         # Training loop with layer-wise weight logging
├── viz.py           # Script to visualize weight clustering (histogram evolution)
├── exec.sh          # Bash script for automated execution
├── requirements.txt # Python dependencies
└── README.md        # Project documentation
```

---

## 2. Implementation Components

### `model.py`
Uses `torchao`'s `Int8DynActInt4WeightQATQuantizer` (group size 128) to replace each `nn.Linear` in Phi-2 with an `Int8DynActInt4WeightQATLinear`. Each of these holds `FakeQuantizer` submodules for its activations and weights, which use the **Straight-Through Estimator (STE)**: values are rounded during the forward pass, but gradients pass through unchanged during the backward pass.

### `train.py`
Executes the fine-tuning phase. It snapshots the FP32 *latent* weights of the first transformer layer (`model.model.layers[0]`: `mlp.fc1` and `self_attn.q_proj`) before training, periodically during training, and at the end of each epoch. Fake quantization only happens in the forward pass, so these stored weights stay continuous. They don't sit exactly on the grid, but training should move them so that quantizing them costs less accuracy.

### `viz.py`
Generates histograms of the logged latent weights from the initial snapshot through the end of training. It also tracks the **INT4 group-wise quantization error**: the same symmetric, group-size-128 grid that the quantizer uses. A falling error means the weights are adapting to the INT4 grid.

---

## 3. Pipeline Checkpoints

* **The STE "Detour":** The **Straight-Through Estimator (STE)** allows gradients to bypass the "rounding" during backpropagation, effectively enabling the optimizer to treat the rounding as an identity function while the forward pass still experiences the error.
* **Grid Adaptation:** QAT trains the high-precision weights to tolerate the rounding they will undergo at deployment. Check the INT4 quantization error in `clustering_report.txt` and `*_metrics.png` to see how far the weights adapted. With the default short run (375 optimizer steps at lr 1e-5), expect only small changes.
* **Deployment:** After training, `train.py` calls `quantizer.convert(model)` (via `convert_qat_model()` in `model.py`) to replace the fake-quantized linears with INT8-activation / INT4-weight linears. Only the converted model is saved: its state dict goes to `qat_outputs/final_model_converted/model_8da4w.pt`, with the tokenizer alongside. The FP32 QAT checkpoint is not kept.

---

## 4. Industrial Context
This pipeline is based on production-grade standards used by silicon vendors to prepare LLMs for on-device inference. By using QAT instead of Post-Training Quantization (PTQ), you recover the accuracy lost to precision reduction, ensuring high-performance inference on mobile NPUs and edge accelerators.