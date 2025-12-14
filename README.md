# ResNet-Transformer for Waste Classification

**Deep Learning Assignment 2** — Università degli Studi di Bergamo  
**Student:** Amin Borqal (1073928)  
**Professor:** Roy Subhankar

---

## Project Overview

This project implements a hybrid **ResNet-Transformer** classifier for waste image classification into 9 categories: Cardboard, Food Organics, Glass, Metal, Miscellaneous Trash, Paper, Plastic, Textile Trash, and Vegetation.

![Dataset samples](figures/labels.png)

---

## Architecture

The model combines the strengths of CNNs and Transformers:

| Component | Description |
|-----------|-------------|
| ResNet-18 backbone | Pre-trained on ImageNet, last two layers removed |
| Feature maps | 7 × 7 × 512 dimensional output |
| Projection layer | Maps 512-dim features to embedding dimension |
| CLS token | Learnable token prepended for classification |
| Positional embeddings | Encode spatial information of patches |
| Transformer encoder | Multi-head self-attention layers |
| Classification head | LayerNorm + Linear on CLS token output |

![Architecture](figures/architecture.png)

---

## Experimental Setup

**Training configuration:**
- Train/Validation split: 80/20 with fixed seed (42)
- Optimizer: Adam (lr = 10⁻⁴)
- Loss: CrossEntropyLoss
- Early stopping: patience = 5 epochs
- Hardware: MacBook Air M3 (CPU), 16 GB RAM

---

## Hyperparameter Tuning

Four configurations were explored, varying embedding dimension, attention heads, transformer layers, data augmentation, and backbone fine-tuning:

| Config | EMBED_DIM | HEADS | LAYERS | Extras | Best Val Acc |
|--------|-----------|-------|--------|--------|--------------|
| 1 | 256 | 8 | 2 | — | 78.05% |
| 2 | 128 | 4 | 3 | — | 77.14% |
| 3 | 512 | 8 | 4 | — | 79.10% |
| **4** | **256** | **8** | **2** | **Aug + Unfreeze layer4** | **80.15%** |

**Configuration 4** achieved the best results by combining the baseline architecture with data augmentation (RandomCrop, RandomHorizontalFlip, ColorJitter) and partial backbone fine-tuning (unfreezing ResNet layer4).

---

## Learning Curves

| Config 1 | Config 2 |
|----------|----------|
| ![Config 1](figures/config1.png) | ![Config 2](figures/config2.png) |

| Config 3 | Config 4 (Best) |
|----------|-----------------|
| ![Config 3](figures/config3.png) | ![Config 4](figures/config4.png) |

---

## Key Findings

- **Data augmentation + fine-tuning** provided the largest performance gain (+2.1% over baseline)
- **Larger model capacity** (Config 3) offered moderate improvements (+1.05%)
- **Reduced capacity** (Config 2) hurt performance (-0.91%)
- The pre-trained ResNet-18 backbone benefits from partial fine-tuning on the target dataset

---

## Repository Contents

```
├── Assignment2.ipynb              # Training notebook with all configurations
├── Evaluation_assignment2.ipynb   # Evaluation notebook for test set
├── DLassignment2_AminBorqal.pdf   # Project report
├── figures/
│   ├── architecture.png
│   ├── labels.png
│   ├── config1.png
│   ├── config2.png
│   ├── config3.png
│   └── config4.png
└── README.md
```

---

## Model Weights

The best model (Configuration 4) is hosted on HuggingFace:  
🔗 [huggingface.co/aminb00/assignment2](https://huggingface.co/aminb00/assignment2)

---

## References

- He, K., et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016.
- Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS 2017.
- Dosovitskiy, A., et al. (2020). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. arXiv:2010.11929.