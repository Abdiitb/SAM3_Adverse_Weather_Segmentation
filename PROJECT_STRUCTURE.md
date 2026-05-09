# Project Structure

> **Note:** This repository is built on top of the original [SAM3](https://github.com/nizhib/sam3) codebase. The core model code under `sam3/` is from the upstream project. Custom experiment and application code has been layered on top without modifying the original source.

---

## Directory Overview

```
sam3/
├── sam3/                   # Original SAM3 source (upstream, do not modify)
├── sam3_app/               # Custom application code (see below)
├── experiments/            # Custom experiment scripts (see below)
├── examples/               # Upstream usage notebooks
├── scripts/                # Evaluation/result extraction utilities
├── segmentation_eval/      # Segmentation evaluation helpers
├── results/                # Output masks and evaluation scores
├── pyproject.toml
├── README.md
└── README_TRAIN.md
```

---

## Custom Code (My Work)

### `sam3_app/`
Custom application layer built on top of the SAM3 model. Contains the inference pipeline and a simple app entrypoint.

| File | Description |
|---|---|
| `app.py` | Application entrypoint — sets up and runs the inference pipeline |
| `inference.py` | Custom inference logic wrapping SAM3 model calls |
| `requirements.txt` | Dependencies specific to the app |
| `__init__.py` | Package init |

### `experiments/`
Custom experiment scripts for fine-tuning and evaluation. All scripts here are written specifically for my experiments on top of SAM3.

| File | Description |
|---|---|
| `train_sam3_lora_weather.py` | LoRA fine-tuning of SAM3 on weather-degraded images (v1) |
| `train_sam3_lora_weather_2.py` | Revised LoRA fine-tuning with updated config/data pipeline (v2) |
| `extract_instance_bboxes.py` | Extracts per-instance bounding boxes from datasets for evaluation |
| `evaluate_oracle_bboxes.py` | Evaluates model using oracle (ground-truth) bounding box prompts |
| `results/` | Saved experiment artifacts and outputs |

---

## Upstream / Original SAM3 Code

### `sam3/`
The core SAM3 library from the original repository. Contains the model architecture, training utilities, evaluation code, and agent scaffolding. **Do not modify these files** to keep the upstream clean and easy to update.

```
sam3/
├── model/              # Model architecture
├── model_builder.py    # Model construction helpers
├── train/              # Training loop and utilities
├── eval/               # Evaluation metrics and helpers
├── agent/              # Agent scaffolding
├── sam/                # SAM backbone integration
├── perflib/            # Performance/profiling utilities
├── assets/             # Static assets
├── visualization_utils.py
├── logger.py
└── __init__.py
```

### `examples/`
Jupyter notebooks from the upstream repo demonstrating standard SAM3 usage patterns (image prediction, video prediction, agent usage, SACO evaluation, etc.).

### `scripts/`
Upstream utility scripts for extracting and summarising evaluation results across benchmarks (OdinW, Roboflow VL-100).

### `segmentation_eval/`
Scripts for running semantic segmentation evaluation, generating masks, and renaming/cleaning dataset files (used with Cityscapes).

---

## Results

### `results/`
Stores generated segmentation masks and evaluation score JSON files produced by the experiment and evaluation scripts.

---

## Key Files

| File | Description |
|---|---|
| `README.md` | Original SAM3 README |
| `README_TRAIN.md` | Original training guide |
| `pyproject.toml` | Package configuration |
| `CONTRIBUTING.md` | Contribution guidelines (upstream) |
| `LICENSE` | License (upstream) |
