# BML — Bipartite Matching Learning

> A PyTorch pipeline for learning to sort sequences via Hungarian matching and noise-augmented permutation encoders.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Repository Layout](#repository-layout)
4. [Loss Functions](#loss-functions)
5. [Configuration](#configuration)
6. [Quick Start](#quick-start)
7. [Pipeline Flow](#pipeline-flow)
8. [Outputs](#outputs)
9. [Known Bugs Fixed](#known-bugs-fixed)
10. [Optional ConvNext Backbone](#optional-convnext-backbone)
11. [Extending the Project](#extending-the-project)
12. [Dependencies](#dependencies)

---

## Overview

BML (Bipartite Matching Learning) trains a neural network to sort arbitrary sequences of numbers by learning a **permutation encoder**. Instead of supervising the model with a differentiable sort, BML uses the **Hungarian algorithm** to solve a bipartite matching problem at every training step, then estimates gradients via **finite-difference perturbations** of the score matrix.

The project is built entirely in PyTorch and is structured as a flat package that can be driven from the command line or imported as a library.

---

## Architecture

The model consists of two co-trained networks:

| Network | Role |
|---|---|
| **Encoding_Net (φ encoder)** | Maps each scalar input through a small MLP to a square log-alpha score matrix. The Hungarian solver is applied to predict the output permutation. |
| **Sigma_Net (σ encoder)** | Maps the raw input to a noise scale σ. During training, Gumbel or logistic noise scaled by σ is injected into the log-alpha matrix before matching, encouraging exploration. |

Training uses **two optimisers in parallel**:

- **Adam** (`lr = mu_lr`) on the φ encoder, guided by a finite-difference direction matrix derived from perturbing the score matrix towards ground-truth positions.
- **SGD** (`lr = sigma_lr`) on the σ encoder, minimising the product of noise and gradient direction.

An **early-stopping** condition halts training when the mean L2 sorting loss does not improve for `early_stop_patience` consecutive epochs, saving the best checkpoint automatically.

### Training Loop (per epoch)

```
x_in (unsorted)
    │
    ▼
Encoding_Net ──► log_alpha (B, N, N)
    │
    ├── Sigma_Net ──► σ
    │
    ▼
log_alpha + σ·noise  ──► Hungarian Matching ──► predicted permutation
    │
    ▼
L2 sorting loss  ──►  finite-difference direction matrix
    │
    ├── encoder_loss ──► Adam step (φ)
    └── sigma_loss   ──► SGD step (σ)
```

---

## Repository Layout

```
bml_project/
│
├── BML.py              # Core model: Encoding_Net, Sigma_Net, Direct_Permutation
├── BML_ops.py          # Tensor helpers: sampling, matching, permutation utilities
├── ConvNext.py         # Optional ConvNext-Tiny vision backbone
│
├── losses.py           # L2, L1, Permutation, Combined loss functions
├── pipeline.py         # BMLPipeline orchestration class + load_config()
├── main.py             # CLI entry point  (train | eval | train_eval)
├── train.py            # Standalone training script with loss-curve export
├── test.py             # Standalone evaluation script
│
├── pipeline.yaml       # Central config — single source of truth
├── __init__.py         # Package public API
│
├── Model_pkls/         # Saved model checkpoints  (auto-created)
└── Reports/            # Training logs and evaluation results  (auto-created)
```

### File Descriptions

| File | Category | Description |
|---|---|---|
| `BML.py` | Core Model | `Encoding_Net`, `Sigma_Net`, `Direct_Permutation` — forward pass, training loop, `evaluate()`, noise sampling |
| `BML_ops.py` | Operations | Tensor helpers: `uniform_ordered_sample`, `hungarian_matching`, `kendall_tau`, permutation conversion utilities |
| `losses.py` | Losses | `L2SortingLoss`, `L1SortingLoss`, `PermutationLoss`, `CombinedSortingLoss` and non-differentiable metric helpers |
| `pipeline.py` | Orchestration | `BMLPipeline` class with `build_train_set`, `train`, `evaluate`, `log`, `run` + `load_config()` YAML loader |
| `main.py` | Entry Point | CLI with `--mode train \| eval \| train_eval`, `--config`, `--checkpoint` flags |
| `train.py` | Training | Standalone training script with loss-curve PNG export and per-run text log |
| `test.py` | Evaluation | Standalone evaluation with `--verbose` per-sample output and aggregate metrics |
| `pipeline.yaml` | Config | Central YAML: all hyperparameters, paths, ConvNext settings |
| `__init__.py` | Package API | Re-exports every public symbol for `import bml_project`-style access |
| `ConvNext.py` | Backbone | ConvNext-Tiny vision backbone (optional); used when pipeline mode = `vision` |

---

## Loss Functions

All loss classes are defined in `losses.py` and operate on `(B, N)` tensors where `B` is batch size and `N` is sequence length.

| Class | Formula / Purpose |
|---|---|
| `L2SortingLoss` | MSE between ground-truth sorted sequence and sequence recovered by the predicted permutation |
| `L1SortingLoss` | MAE variant of `L2SortingLoss` |
| `PermutationLoss` | Row-wise cross-entropy between the log-alpha score matrix and the one-hot GT permutation matrix |
| `CombinedSortingLoss` | `λ_l2 · L2 + λ_perm · PermCE` — primary training objective; returns `dict{total, l2, perm}` |

All classes accept a `reduction` argument: `"mean"` (default) | `"sum"` | `"none"`.

Two non-differentiable metric helpers are also provided for logging only:

- `proportion_wrong` — fraction of incorrectly placed individual elements
- `proportion_any_wrong` — fraction of sequences with at least one positional error

### Usage Example

```python
from losses import CombinedSortingLoss

loss_fn = CombinedSortingLoss(lambda_l2=1.0, lambda_perm=0.1)

losses = loss_fn(
    ordered,           # (B, N) ground-truth sorted values
    random,            # (B, N) unsorted input values
    pred_permutation,  # (B, N) int predicted permutation
    log_alpha,         # (B, N, N) raw score matrix
    gt_permutation,    # (B, N) int ground-truth permutation
)
print(losses["total"], losses["l2"], losses["perm"])
```

---

## Configuration

All hyperparameters live in `pipeline.yaml`. The file is divided into named sections that are flattened into a single dict at runtime by `load_config()`.

### Full Parameter Reference

| Parameter | Section | Default | Description |
|---|---|---|---|
| `n_numbers` | data | `5` | Sequence length / permutation size |
| `batch_size` | data | `10` | Sequences per training step |
| `prob_inc` | data | `1.0` | Probability of generating an increasing-order sample |
| `test_set_size` | data | `1` | Number of test sequences evaluated at the end |
| `samples_per_train` | model | `5` | Noise samples per φ representation during training |
| `n_units` | model | `32` | Hidden layer width in `Encoding_Net` |
| `keep_prob` | model | `1.0` | 1 − dropout probability |
| `n_epochs` | training | `2000` | Maximum training epochs |
| `early_stop_patience` | training | `50` | Epochs without improvement before early stop |
| `mu_lr` | optimizer | `0.1` | Adam lr for φ encoder |
| `sigma_lr` | optimizer | `1e-6` | SGD lr for σ encoder |
| `epsilon` | noise | `12` | Initial finite-difference perturbation magnitude |
| `noise_type` | noise | `"gumbel"` | Noise distribution: `gumbel` or `logistic` |
| `train_noise_factor` | noise | `true` | Whether to add noise to log-alpha during training |
| `lambda_l2` | loss | `1.0` | Weight for L2 sorting loss component |
| `lambda_perm` | loss | `0.1` | Weight for permutation cross-entropy component |

---

## Quick Start

### Installation

```bash
pip install torch numpy scipy lapjv matplotlib pyyaml timm
```

### Full Pipeline (train + evaluate)

```bash
python main.py
# or explicitly:
python main.py --config pipeline.yaml --mode train_eval
```

### Training Only

```bash
python train.py
# with CLI overrides:
python train.py --n_numbers 7 --n_epochs 3000 --batch_size 32
```

### Evaluation Only

```bash
python test.py
# specify a checkpoint:
python test.py --checkpoint Model_pkls/5_5_best_state_dict.pkl
# verbose per-sample output over 50 test sequences:
python test.py --verbose --test_set_size 50
```

### Using as a Library

```python
from pipeline import BMLPipeline, load_config

cfg = load_config("pipeline.yaml")
pl = BMLPipeline(cfg)
results = pl.run()

# results keys: model, train_loss_history, epoch_history, sigma_history, test_metrics
print(results["test_metrics"])
# {
#   'mean_l2': ...,
#   'mean_l1': ...,
#   'prop_wrong': ...,
#   'prop_any_wrong': ...,
#   'kendall_tau': ...
# }
```

---

## Pipeline Flow

`BMLPipeline.run()` executes the following steps in order:

```
1. build_train_set()
      └── uniform_ordered_sample() generates batch_size sorted/unsorted pairs

2. train()
      └── Direct_Permutation.train_model() runs for up to n_epochs
      └── Best checkpoint saved to  Model_pkls/<n>_<spt>_best_state_dict.pkl
      └── Early stopping fires if no improvement for early_stop_patience epochs

3. Load best checkpoint
      └── Fresh Direct_Permutation constructed
      └── Saved state dict loaded from Model_pkls/

4. evaluate()
      └── test_set_size held-out sequences generated
      └── L2, L1, prop_wrong, prop_any_wrong, kendall_tau computed

5. log_test_results()
      └── Aggregate metrics appended as a tab-separated row to Reports/
```

---

## Outputs

| Path | Contents |
|---|---|
| `Model_pkls/<n>_<spt>_best_state_dict.pkl` | Best `perm_encoder` state dict saved during training |
| `Reports/training_log.txt` | Tab-separated training run summary (one row per run) |
| `Reports/Direct_bipartite_matching_signal-to-noise_log.txt` | Tab-separated test metrics (one row per evaluation) |
| `Reports/training_curve_n<N>_spt<S>.png` | Loss and sigma curves — generated by `train.py` only |

---

## Known Bugs Fixed

The following bugs were identified in the original source files and corrected in this codebase:

| File | Bug | Fix |
|---|---|---|
| `__init__.py` | `prb_inc` key typo | Renamed to `prob_inc` |
| `__init__.py` | `samples_per_train` key mismatch | Renamed to `samples_per_num_train` to match `BML.py` |
| `__init__.py` | `n_spochs` typo | Renamed to `n_epochs` |
| `BML.py` | `.detech()` typo | Corrected to `.detach()` |
| `BML.py` | `trained_models_path` variable name | Renamed to `trained_model_path` to match module-level definition |
| `BML.py` | `build_l2s_loss` call | Renamed to `build_l2_loss` to match the method definition |
| `BML.py` | `direction_encoder_gradient_calculate` call | Renamed to `calculate_direction_encoder_gradient` |
| `BML.py` | `torch.nn.function.one_hot` | Corrected to `torch.nn.functional.one_hot` |
| `BML.py` | `eval_ordered(repeat_factor, 1)` called as a function | Corrected to `eval_ordered.repeat(repeat_factor, 1)` |
| `BML.py` | `evaluate()` passes wrong argument count to `build_l2_loss` | Corrected argument order and count |
| `BML_ops.py` | `x.ndiim` typo inside `kendall_tau` | Corrected to `x.ndim` |

---

## Optional ConvNext Backbone

`ConvNext.py` provides a **ConvNext-Tiny** backbone (`depths=[3,3,9,3]`, `dims=[96,192,384,768]`) that can serve as a vision feature extractor when the pipeline is extended to image inputs. It is imported optionally in `__init__.py`; the rest of the pipeline does not depend on it.

The `implementation()` function downloads pretrained **ImageNet-1k** weights from Facebook's public S3 bucket and loads the matching parameters, printing a count of unmatched keys.

```python
from ConvNext import implementation
import torch

model    = implementation(pretrained=True)
rgb      = torch.rand(2, 3, 256, 256)
features = model(rgb)   # list of 4 multi-scale feature maps

for i, ft in enumerate(features):
    print(i, ft.shape)
# 0  torch.Size([2,  96, 64, 64])
# 1  torch.Size([2, 192, 32, 32])
# 2  torch.Size([2, 384, 16, 16])
# 3  torch.Size([2, 768,  8,  8])
```

---

## Extending the Project

**New loss function** — Subclass `nn.Module` in `losses.py`, add it to `CombinedSortingLoss`, and expose it via `__init__.py`.

**Custom noise distribution** — Add a `sample_<type>()` method to `Direct_Permutation` in `BML.py` and register it in the `sampler_map` dicts inside both `phi_and_gamma()` and `phi_sigma_gamma()`.

**Longer sequences** — Increase `n_numbers` in `pipeline.yaml`. No code changes are required; the score matrix and Hungarian solver scale automatically.

**Vision mode** — Wrap `ConvNext.implementation()` to extract feature vectors, replace `uniform_ordered_sample` with image data loaders, and feed the flattened feature scores as the unsorted input sequence.

**Custom evaluation metric** — Add a function to `losses.py`, call it inside `Direct_Permutation.evaluate()` in `BML.py`, and return it alongside the existing metrics.

---

## Dependencies

| Package | Purpose |
|---|---|
| `torch` | Core deep learning framework |
| `numpy` | Array operations and random sampling |
| `scipy` | `kendalltau` metric; `linear_sum_assignment` reference implementation |
| `lapjv` | Fast Jonker-Volgenant solver for the linear assignment problem |
| `matplotlib` | Loss-curve PNG export in `train.py` |
| `pyyaml` | YAML config loading in `pipeline.py` |
| `timm` | `trunc_normal_` and `DropPath` used by ConvNext blocks |

---

*BML Project · PyTorch Bipartite Matching Learning · v1.0.0*
