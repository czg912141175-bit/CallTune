# CallTune
### A Reproducible QLoRA Fine-Tuning Pipeline for Structured Function Calling

CallTune is an experimental project focused on improving structured function calling through supervised fine-tuning (SFT) and Quantized Low-Rank Adaptation (QLoRA).

The project builds a reproducible pipeline for tool selection, argument extraction, missing-argument clarification, and unsupported-tool rejection.

**Current stage:** General Function Calling Baseline
**Base model:** Qwen/Qwen3-1.7B
**Fine-tuning:** QLoRA with NF4 quantization
**Hardware:** NVIDIA GeForce RTX 5080 (16 GB)

---

## 1. Project Objectives

The project investigates whether parameter-efficient fine-tuning can improve a language model's ability to:

- Select the appropriate tool based on user intent.
- Extract structured arguments from natural language.
- Identify missing required arguments.
- Ask for clarification instead of inventing missing information.
- Reject requests that cannot be handled by available tools.
- Generate outputs conforming to a predefined JSON protocol.

The current implementation provides a controlled baseline before extending the system to enterprise IT operations.

## 2. Supported Tools

The current tool schema includes:

| Tool | Capability |
|---|---|
| calculator | Basic mathematical calculations |
| weather_lookup | Weather information queries |
| unit_converter | Length unit conversion |

These tools are used to construct controlled function-calling training and evaluation tasks.

## 3. Dataset Development

The datasets are self-constructed pilot datasets designed for controlled experiments.

### SFT datasets

| Version | Training samples | Validation samples |
|---|---:|---:|
| v0 | 160 | 40 |
| v1.1 | 176 | 40 |
| v1.2 | 196 | 40 |

The dataset evolution focuses on improving the model's ability to distinguish between complete and incomplete tool arguments.

### Evaluation datasets

| Dataset | Samples | Main purpose |
|---|---:|---|
| Dev v1 | 30 | Initial function-calling evaluation |
| Dev v2 | 12 | Missing-argument focused evaluation |
| Dev v3 | 24 | Generalization and unsupported-tool evaluation |

Dev v3 includes:

- 12 missing-argument cases
- 8 basic tool-calling cases
- 4 unsupported-tool cases

Dataset builders and independent audit scripts are included in the repository.

## 4. Fine-Tuning

The project uses Qwen3-1.7B with NF4 quantization and LoRA-based parameter-efficient fine-tuning.

### QLoRA v3 training configuration

| Parameter | Value |
|---|---|
| Base model | Qwen/Qwen3-1.7B |
| Training samples | 196 |
| Validation samples | 40 |
| Epochs | 2 |
| Learning rate | 1e-4 |
| Gradient accumulation | 8 |
| Quantization | NF4 |
| Trainable parameters | 8,716,288 |

### Training observations

The best validation checkpoint was obtained at Epoch 1.

| Metric | Result |
|---|---:|
| Initial validation loss | 0.284215 |
| Epoch 1 validation loss | 0.008308 |
| Epoch 2 validation loss | 0.021659 |
| Best epoch | 1 |

The second epoch showed increased validation loss, so the best checkpoint was retained.

These results describe the training pilot and should not be interpreted as evidence of production-level generalization.

## 5. Evaluation Framework

The evaluation pipeline compares the Base Model and multiple QLoRA versions.

Evaluation metrics include:

- JSON validity
- Protocol validity
- Action accuracy
- Tool accuracy
- Argument accuracy
- Missing-argument accuracy
- Exact match

The evaluation scripts also preserve sample-level predictions and structured experiment reports.

Three evaluation datasets are used to examine different aspects of model behavior.

Four-model comparisons are included in the experimental reports.

## 6. Repository Structure

```text
CallTune/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── 06-30_*.py
│
├── data/
│   ├── sft_pilot_v0/
│   ├── sft_pilot_v1_1/
│   ├── sft_pilot_v1_2/
│   ├── eval/
│   └── tools_v1.json
│
├── reports/
│   ├── training/
│   ├── evaluation/
│   └── audits/
│
└── checkpoints/   # Excluded from Git
```

The numbered scripts preserve the development history of data construction, model training, evaluation, and auditing.

## 7. Environment

Validated environment:

| Component | Version |
|---|---|
| OS | Windows |
| Python | 3.11.18 |
| PyTorch | 2.11.0+cu128 |
| CUDA Runtime | 12.8 |
| Transformers | 5.22.2 |
| PEFT | 0.21.2 |
| Accelerate | 1.15.0 |
| BitsAndBytes | 0.50.2 |
| GPU | NVIDIA RTX 5080 |

## 8. Reproduction

Activate the validated Conda environment:

```powershell
conda activate calltune
```

Install the recorded dependencies:

```powershell
pip install -r requirements.txt
```

Download or load the base model:

```text
Qwen/Qwen3-1.7B
```

Run the QLoRA v3 training script:

```powershell
python -u .\29_train_qlora_pilot_v3.py
```

Run the four-model evaluation after the corresponding model adapters are available:

```powershell
python -u .\30_evaluate_four_models_dev_v2_v3.py
```

Model weights and checkpoints are intentionally excluded from Git.

## 9. Roadmap

### Stage 1 — General Function Calling Baseline

- [x] Initial SFT data construction
- [x] QLoRA training pipeline
- [x] Dataset quality auditing
- [x] Multiple evaluation datasets
- [x] Four-model evaluation pipeline

### Stage 2 — Enterprise IT Operations Dataset

Planned capabilities:

- Server status inspection
- Log retrieval
- Alert analysis
- Incident diagnosis
- Ticket management
- Operational approval workflows

### Stage 3 — IT Operations Agent

Planned components:

- Domain-specific QLoRA adaptation
- Agent orchestration
- Tool execution
- Permission control
- Human-in-the-loop approval
- Execution auditing

The IT operations dataset and Agent implementation are future development stages, not completed features.

---

## 10. Project Scope

CallTune is currently an experimental research and engineering project.

Its primary objective is to establish a reproducible foundation for structured tool calling before extending it to practical enterprise IT operations scenarios.