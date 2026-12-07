# C2BAG-SIGL: Context-Aware Bilinear Attention Graph with Sparse Information Gating for Session-Based Recommendation

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the implementation of **C2BAG-SIGL**, a graph-based architecture for **Multi-Behavior Session-Based Recommendation (MBSBR)** using the RetailRocket e-commerce dataset.
This project was developed as the final coursework for the **Intelligent Business (CT255)** course at Can Tho University.
## Overview
Session-based recommendation in e-commerce faces several challenges, including noisy interactions, loss of behavioral context caused by item-level aggregation, and popularity bias.
**C2BAG-SIGL** addresses these challenges through four main components:
1. **Event-level Temporal DAG:** Preserves the chronological sequence of user interactions and their behavioral types (e.g., `view → add-to-cart → purchase`) instead of collapsing all interactions into a single item node.
2. **Context-Aware Edge Pruning:** Employs a Bilinear Low-Rank Scorer combined with Gumbel-Sigmoid and the Straight-Through Estimator (STE) to dynamically identify and remove noisy graph edges while preserving important skeleton edges.
3. **Temporal Message Passing:** Incorporates a learnable temporal decay mechanism to model the influence of interactions based on their time intervals, together with gated residual updates.
4. **Popularity Debiasing:** Applies Logit Adjustment to mitigate item popularity bias and a Primal-Dual optimization mechanism to dynamically regulate the sparse edge loss.
## Installation and Dataset Preparation
We recommend using a Python virtual environment such as Anaconda or `venv`.
### 1. Clone the Repository
```bash
git clone https://github.com/thanhhpz/c2bag_sigl.git
cd c2bag_sigl
```
### 2. Install Dependencies
```bash
pip install -r requirements.txt
```
### 3. Prepare the Dataset
We evaluate C2BAG-SIGL using the **RetailRocket e-commerce dataset**.
Download the dataset from Kaggle:
[RetailRocket E-commerce Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)
Place the downloaded `events.csv` file in the following directory:
```text
data/raw/retailrocket/events.csv
```
**Optional: Generate a Synthetic Dataset**
If the original dataset is unavailable, you can generate a small synthetic dataset to test the data-processing and training pipeline:
```bash
python -m src.make_fake_data
```
Note that synthetic data is intended only for pipeline verification and must not be used to report experimental results.
## Quick Start
### 1. Data Preprocessing
Run the preprocessing script to process the RetailRocket event data, construct sessions, perform chronological splitting, build the item vocabulary, and generate training samples using session prefixes.
The `--keep_unk` option retains evaluation samples containing unknown items according to the preprocessing and evaluation protocol.
```bash
python -m src.preprocessing.preprocess_retailrocket --input data/raw/retailrocket/events.csv --keep_unk
```

### 2. Training and Evaluation
Train the model using the default configuration (60 epochs with early stopping):
```bash
python -m src.training.train --seed 42 --tag full
```
To perform a quick smoke test and verify that the training pipeline runs correctly:
```bash
python -m src.training.train --epochs 2 --max_train_batches 20 --max_eval_batches 10 --tag smoke_test
```
**Checkpoint and Resume Training**
The trainer automatically saves the latest training checkpoint as:
```text
last_checkpoint.pth
```
The checkpoint stores the model parameters and training states required to resume training.
If training is interrupted, execute the same command with the same configuration to resume from the latest saved checkpoint, provided that automatic checkpoint recovery is enabled and the checkpoint is compatible with the current experiment.

### 3. Ablation and Ladder Studies
To reproduce the ablation and ladder study experiments (corresponding to Tables 4-8 and 4-9 in the report), run:
**Ablation Study:**
```bash
python -m scripts.run_ablation --seeds 42,43,44 --group ablation
```
**Ladder Study:**
```bash
python -m scripts.run_ablation --seeds 42,43,44 --group ladder
```
These experiments evaluate the contributions of individual architectural components, including Gumbel-based edge pruning and temporal decay.

### 4. Statistical Significance Testing
To estimate p-values and 95% confidence intervals using **Session-Level Cluster Bootstrap**, run:
```bash
python -m scripts.significance --ref full --others baseline_1,baseline_2 --seeds 42,43,44
```
Session-level clustering accounts for the dependence between prefix samples originating from the same session, avoiding the assumption of independence between individual prefixes.
## 📂 Project Structure

```text
c2bag_sigl/
│
├── configs/                  # Experiment and hyperparameter configurations
│
├── data/
│   ├── raw/                  # Original RetailRocket events.csv
│   └── processed/            # Preprocessed datasets and generated samples
│
├── results/                  # Checkpoints, training logs, and evaluation metrics
│
├── scripts/
│   ├── run_ablation.py       # Ablation and ladder study experiments
│   └── significance.py       # Session-level cluster bootstrap analysis
│
├── src/
│   ├── __init__.py
│   ├── config.py             # Model and training configurations
│   │
│   ├── datasets/             # PyTorch datasets and graph collate functions
│   │
│   ├── graph/                # Event-level temporal DAG construction
│   │
│   ├── models/
│   │   ├── attention.py      # Session attention readout
│   │   ├── c2bag_sigl.py     # Main model architecture and loss functions
│   │   ├── debias.py         # Logit adjustment and primal-dual sparse loss
│   │   ├── edge_sampler.py   # Gumbel-Sigmoid edge pruning
│   │   ├── embedding.py      # Event and node initialization
│   │   └── message_passing.py # Temporal message passing
│   │
│   ├── preprocessing/        # RetailRocket data preprocessing pipeline
│   │
│   ├── training/             # Training, evaluation, and checkpoint management
│   │
│   └── make_fake_data.py     # Synthetic dataset generation
│
├── requirements.txt
└── README.md
```

## Citation
If you find this implementation useful for your research or coursework, please consider citing:

```bibtex
@misc{c2bag_sigl_2026,
  title={C2BAG-SIGL: Context-Aware Bilinear Attention Graph with Sparse Information Gating for Multi-Behavior Session-Based Recommendation},
  author={Huynh Phuoc Thanh},
  year={2026},
  howpublished={\url{https://github.com/thanhhpz/c2bag_sigl}},
  note={Course project for CT255 - Business Intelligent , Can Tho University}
}
```

## 📄 License

This project is licensed under the **MIT License**. See the `LICENSE` file for details.
