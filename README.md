# Rock-Paper-Scissors Image Classification

> CNN trained from scratch versus transfer learning for 3-class hand-gesture classification.

![domain](https://img.shields.io/badge/domain-Computer%20vision-0A66C2)
![status](https://img.shields.io/badge/status-portfolio-555)
![license](https://img.shields.io/badge/license-MIT-blue)

**Domain:** Computer vision · Academic  ·  **Topics:** `computer-vision` `cnn` `transfer-learning` `tensorflow`

---

## 1. Problem

How much does transfer learning buy on a small image dataset compared with a well-tuned CNN from scratch?

## 2. Approach

Kaggle rock-paper-scissors dataset, a from-scratch CNN with augmentation and batch-norm ablations, versus pretrained backbones; confusion matrices and experiment comparison.

## 3. Architecture

```mermaid
flowchart LR
  D[Kaggle RPS images] --> Aug[Augmentation]
  Aug --> S[CNN from scratch] & T[Transfer learning]
  S & T --> E[Metrics + confusion matrices]
```

## 4. Key capabilities

- Augmentation and BN ablations
- Transfer-learning comparison
- Reproducible notebook

## 5. Tech stack

Python 3.12 · TensorFlow/Keras · Kaggle API

## 6. Quickstart

```bash
pip install -r requirements.txt     # needs ~/.kaggle/kaggle.json
jupyter notebook image-classification.ipynb
```

## 7. Project structure

| Path | Purpose |
|---|---|
| `*.ipynb` | Experiments |
| `img/` | Figures |

## 8. Design decisions

- Ablate one factor at a time.

## 9. Status & data policy

Coursework (Master's in AI).

This repository is **data-agnostic**: it contains no client data, personal data, credentials or proprietary
datasets. Inputs are supplied by the user at runtime and are never committed.

## 10. Author & license

Built by **[Álvaro Vaquero Serantes](https://github.com/alvarovaqueroserantes)** — physicist turned AI solutions
engineer (AI FDE · AI Engineer · AI Solutions Architect).

License: MIT. Detailed legacy documentation: [`docs/overview.md`](docs/overview.md).
