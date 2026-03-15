# Constrained Adaptive Attack (CAA) — NeurIPS 2024 , WHite BOX and Black BOX attacks

> Implementation and benchmark of all attacks from  
> **"Constrained Adaptive Attack: Effective Adversarial Attack Against Deep Neural Networks for Tabular Data"**  
> Simonetto, Ghamizi & Cordy — *NeurIPS 2024 Spotlight*

---

## Overview

This repository implements the full adversarial attack framework from the CAA paper on the sklearn **Diabetes dataset**, adapted as a binary classification task. It includes all six attacks studied in the paper — four baselines and two proposed methods — with a complete comparison of their effectiveness, efficiency, and perturbation behaviour.

The paper argues that existing adversarial attacks from computer vision fail on tabular data because they ignore three real-world properties: **categorical features**, **immutable features**, and **feature relationship constraints**. CAA is designed to handle all three.

---

## Paper Summary

| Attack | Type | Key Mechanism |
|--------|------|---------------|
| FGSM | Gradient (1-step) | `x_adv = x + ε·sign(∇L)` |
| BIM | Gradient (iterative) | Iterative FGSM, deterministic start |
| PGD / CPGD | Gradient (iterative) | Random init + multi-restart |
| APGD-CE | Gradient (adaptive) | Adaptive step size, no momentum |
| **CAPGD** *(proposed)* | Gradient (adaptive + momentum) | Momentum + warm-restart + best-iterate tracking |
| **CAA** *(proposed)* | Ensemble | CAPGD ∪ MOEVA (union of gradient + search) |

### CAPGD — Core Innovations over APGD-CE

1. **Momentum accumulation** — `z = α·z + ∇L` (α = 0.75), smoothing gradient direction across steps
2. **Adaptive step halving** — step η halves at checkpoints (22%, 50%, 75% of iterations) when improvement falls below threshold ρ = 0.75
3. **Warm-restart from best iterate** — after halving, jumps back to `x_best` and resets momentum to zero
4. **Best-iterate tracking** — final output is always the highest-loss adversarial example seen across all steps, not just the last

### CAA — The Ensemble Idea

CAPGD (gradient) and MOEVA (evolutionary search) are **complementary** — each finds adversarial examples the other misses. CAA runs both in parallel and for each sample keeps whichever produced the higher cross-entropy loss. This covers more of the input space than either attack alone.

---

## Results

Tested on 111 held-out samples from the binarized Diabetes dataset. Model: deep TabMLP (256→512→256→128, BatchNorm, Dropout). Perturbation budget ε = 0.3 (L∞, standardized feature space).

| Attack | Robust Acc (%) | Success Rate (%) | Time (s) | Mean L∞ |
|--------|:--------------:|:----------------:|:--------:|:-------:|
| Clean (no attack) | 72.07 | — | — | 0.0000 |
| FGSM | 33.33 | 66.67 | 0.02 | 0.3010 |
| BIM | 26.13 | 73.87 | 0.36 | 0.3010 |
| PGD | **21.62** | **78.38** | 1.04 | 0.3010 |
| APGD-CE | 37.84 | 62.16 | 1.22 | 0.3010 |
| CAPGD | 26.13 | 73.87 | 1.04 | 0.3007 |
| MOEVA | 24.32 | 75.68 | 8.61 | 0.2983 |
| CAA | 23.42 | 76.58 | 20.95 | 0.3009 |

### Key Findings

- **CAPGD improves over APGD-CE by +11.71pp** — the paper's core gradient-attack claim holds cleanly
- **PGD outperforms CAPGD by 4.50pp** on this dataset — because all features are continuous with a simple box constraint, PGD's random restarts cover the loss landscape effectively without needing momentum
- **CAA improves over both CAPGD (+2.70pp) and MOEVA (+0.90pp)** via complementarity
- **Complementarity is weak here** — only 2 samples were uniquely fooled by MOEVA; the paper's effect is stronger on datasets with categorical/immutable features where gradient and search attacks diverge more sharply
- All attacks respect the ε budget: constraint violation rate ≈ 0.000 across all methods

### Why Results Differ from the Paper

The diabetes dataset is the easiest possible case for PGD — fully continuous features, no immutability, no cross-feature constraints, low dimensionality (10 features). The paper's gains are largest on datasets like credit scoring, network intrusion detection, and fraud detection where constraints are complex and gradient methods regularly get trapped. The CAPGD vs APGD-CE finding — the paper's most fundamental claim — replicates correctly.

---

## Repository Structure

```
.
├── caa_adversarial_attacks_diabetes.ipynb   # Main notebook — all attacks implemented
└── README.md
```

The notebook is self-contained and structured as 16 cells:

| Cells | Content |
|-------|---------|
| 1–4 | Imports, data preparation, model training, constraint definition |
| 5–8 | Baseline attacks: FGSM, BIM, PGD/CPGD, APGD-CE |
| 9 | **CAPGD** — full implementation with momentum, adaptive steps, warm-restart |
| 10 | **MOEVA** — genetic search with selection, crossover, annealed mutation, elitism |
| 11 | **CAA** — ensemble combining CAPGD and MOEVA via union rule |
| 12–13 | Run all attacks, collect metrics |
| 14 | 5-panel comparison figure |
| 15 | Complementarity analysis (replicates paper Figure 2) |
| 16 | Final summary and quantified findings |

---

## Installation

```bash
pip install torch scikit-learn pandas matplotlib
```

Runs on CPU. No GPU required for this dataset size.

For Google Colab, all dependencies are pre-installed — just open the notebook and run all cells.

---

## Usage

```python
# Run the full benchmark
jupyter notebook caa_adversarial_attacks_diabetes.ipynb
```

To attack your own model and dataset, the attack functions are standalone and take standard PyTorch inputs:

```python
# CAPGD
X_adv, loss_history = capgd(model, X_test, y_test, epsilon=0.3, n_iter=100)

# MOEVA
X_adv = moeva(model, X_test, y_test, epsilon=0.3, n_gen=60, n_pop=40)

# CAA (ensemble)
X_adv, X_capgd, X_moeva, traj = caa(model, X_test, y_test, epsilon=0.3)

# Constraint projection (plug in your own bounds)
X_projected = project_constraints(X_adv, X_orig, epsilon=0.3)
```

---

## Glossary of Key Terms

| Term | Meaning |
|------|---------|
| **Robust accuracy** | Fraction of samples correctly classified after attack (lower = stronger attack) |
| **ε (epsilon)** | Maximum allowed perturbation per feature (L∞ budget) |
| **L∞ norm** | Largest absolute change across all features |
| **L2 norm** | Euclidean distance between clean and adversarial example |
| **Gradient** | Direction in feature space that most increases the model's loss |
| **Projection** | Clipping adversarial examples back into the feasible constraint region |
| **Momentum** | Running accumulation of past gradients to smooth updates |
| **Adaptive step** | Step size that halves when loss improvement stalls |
| **Warm restart** | Jumping back to best iterate after step reduction, resetting momentum |
| **Best-iterate tracking** | Saving the highest-loss adversarial example seen across all steps |
| **Complementarity** | The property that gradient and search attacks fail on different samples |
| **Constraint violation rate** | Fraction of adversarial examples that exceed the ε budget |

---

## Citation

```bibtex
@inproceedings{simonetto2024caa,
  title     = {Constrained Adaptive Attack: Effective Adversarial Attack Against
               Deep Neural Networks for Tabular Data},
  author    = {Simonetto, Thibault and Ghamizi, Salah and Cordy, Maxime},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2024}
}
```

---

## References

- Simonetto et al. (2024) — [NeurIPS Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/3106a1387b24c33bf66682e7ff393d56-Abstract-Conference.html)
- Goodfellow et al. (2014) — FGSM: *Explaining and Harnessing Adversarial Examples*
- Kurakin et al. (2016) — BIM: *Adversarial Machine Learning at Scale*
- Madry et al. (2018) — PGD: *Towards Deep Learning Models Resistant to Adversarial Attacks*
- Croce & Hein (2020) — APGD / AutoAttack: *Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks*
- Simonetto et al. (2022) — MOEVA: *Constrained Evolutionary Multi-objective Adversarial Examples*
