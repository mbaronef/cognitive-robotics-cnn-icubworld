# CNN for Robotic Vision: Hyperparameter Study on iCub World 1.0

Individual coursework for **COMP34212 Cognitive Robotics**, University of Manchester (course led by **Dr. Angelo Cangelosi**). Literature review on deep learning in robotics, plus an experimental study of how architecture and hyperparameter choices affect CNN classification performance on a real robotic vision dataset.

## Overview

The task is 10-way image classification (bananas, bottles, boxes, bread, cans, lemons, pears, peppers, potatoes, yogurt) on **iCub World 1.0**, a dataset collected by the iCub robot that reflects real robotic vision conditions: variable lighting, background, and viewpoint.

The literature review covers deep learning applications across robotics (grasping, autonomous navigation, human-robot interaction, medical robotics), identifying a recurring gap between benchmark performance and robustness under real-world variability - which motivates the experimental part of the report.

## Experiments

8 experiments were run comparing architecture (MLP baseline, shallow CNN, deep CNN), learning rate, batch size, optimizer, and data augmentation:

| Experiment | Configuration | Best Val Accuracy |
|---|---|---|
| Exp0 | MLP baseline | 18.24% |
| Exp1 | Shallow CNN, LR=0.001, Batch=128 | 40.43% |
| Exp2 | Deep CNN, LR=0.001, Batch=128 | **54.77%** |
| Exp3 | Deep CNN, LR=0.01 | 10.04% |
| Exp4 | Deep CNN, LR=0.0001 | 36.93% |
| Exp5 | Deep CNN, LR=0.001, Batch=64 | 53.57% |
| Exp6 | Deep CNN, SGD+momentum | 14.74% |
| Exp7 | Deep CNN, LR=0.001, Batch=64, + data augmentation | **63.27%** |

**Key findings:**
- **Depth matters most among architectural choices** - each step from MLP → shallow CNN → deep CNN gave a substantial accuracy gain, though both CNNs showed clear overfitting (>90% train accuracy vs. <55% validation).
- **Learning rate is highly sensitive** - LR=0.01 (Exp3) failed to converge entirely, dropping to near-random accuracy (10%, consistent with `ln(10)` loss - the entropy of a uniform guess across 10 classes).
- **Optimizer interacts strongly with learning rate** - SGD+momentum underperformed Adam at the same LR, likely needing a higher LR to converge within the training budget.
- **Data augmentation gave the single largest improvement**, +10pp over its non-augmented baseline, while also narrowing the train/validation gap - evidence it genuinely reduced overfitting rather than just adding noise.

## Files

- [`report.pdf`](./report.pdf) — full report: literature review, methodology, results analysis, and conclusions.
- [`notebook.ipynb`](./notebook.ipynb) — training pipeline: data loading, model definitions (MLP, shallow CNN, deep CNN), all 8 experiments, and results comparison.

## Tech Stack

- Python, TensorFlow / Keras