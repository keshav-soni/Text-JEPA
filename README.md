# Text-JEPA: A Latent World Model for Textual Environments

**CS 546 Project**  
**Authors:** Shubham Kumar, Qianwen Wei, Keshav Soni (UIUC)

---

## Overview

Text-JEPA explores Joint-Embedding Predictive Architectures (JEPA) for text-based interactive environments. Traditional generative world models (e.g., Word2World) predict future observations token-by-token in natural language space, incurring heavy computational cost and forcing the model to reconstruct unpredictable, irrelevant rendering details. 

Text-JEPA learns action-conditioned dynamics directly in a compact abstract latent space ($\mathbb{R}^{64}$), predicting future latent states $\hat{z}_{t+1}$ conditioned on action representations $a_t$.

---

## Phase 1: Baseline Architecture

- **Observation Encoder ($\psi_O$):** Frozen `roberta-base` ($D' = 768$) $\to$ Learned Attention Pooling $\to$ Linear Projection ($768 \to 64$) $\to$ $z_t \in \mathbb{R}^{64}$.
- **Action Encoder ($\psi_A$):** Frozen `roberta-base` $\to$ Learned Attention Pooling $\to$ Linear Projection ($768 \to 64$) $\to$ $a_t \in \mathbb{R}^{64}$.
- **Predictor ($P$):** 3-layer MLP with GELU activations: $128 \to 512 \to 512 \to 64$.
- **Multi-step Rollout:** $K = 3$ autoregressive rollout steps in latent space with discounted MSE loss.
- **Regularization:** SigReg (Sketched Isotropic Gaussian Regularizer) to prevent representation collapse without needing EMA target encoders.
- **Target Environment:** ALFWorld text environment.

---

## Directory Structure

```
Text-JEPA/
├── configs/                  # Experiment configuration files (.yaml)
├── data/
│   ├── trajectories/         # Offline trajectory storage (.jsonl)
│   ├── dataset.py            # PyTorch sliding-window dataset
│   └── collect_trajectories.py # ALFWorld trajectory generator
├── models/
│   ├── encoders.py           # Observation and Action Encoders (RoBERTa + Head)
│   ├── predictor.py          # 3-layer MLP Dynamics Predictor
│   └── text_jepa.py          # Full model orchestrator
├── losses/
│   ├── prediction_loss.py    # Multi-step rollout MSE loss
│   └── sigreg.py             # Sketched Isotropic Gaussian Regularizer
├── tests/                    # Unit and integration tests
├── train.py                  # Model training script
└── evaluate.py               # Evaluation with Identity & Action-Scramble baselines
```

---

## Setup & Quickstart

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run unit tests
pytest tests/
```
