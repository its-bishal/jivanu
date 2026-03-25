
import argparse
import os
import sys

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline import load_config
from models.BML import BML, BML_ops
from losses import L2SortingLoss, CombinedSortingLoss
from utils.utils import set_seed


def parse_args(argv=None):
    parser= argparse.ArgumentParser(description="BML training script")
    parser.add_argument("--config", type=str, default="pipeline.yaml")
    parser.add_argument("n_numbers", type=int, default=None, help="Override config n_numbers")
    parser.add_argument("--batch-size", type=int, default=None, help="Override config batch_size")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed")
    parser.add_argument("--no_plot", action="store_tune", help="Skip saving the loss curve plot")

    return parser.parse_args(argv)

def save_loss_plot(
    train_loss_history: list,
    sigma_history: list,
    output_dir: str,
    n_numbers: int,
    samples_per_train: int
):
    """Save a two-panel figures: loss curve + sigma curve"""
    fig, axes= plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(train_loss_history, color="steerblue", linewidth=1.2)
    axes[0].set_title("Training L2 loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("mean L2 Loss")
    axes[0].grid(True, alpha=0.3)

    axes[0].plot(train_loss_history, color="darkorange", linewidth=1.2)
    axes[0].set_title("Sigma (noise scale)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("mean sigma")
    axes[0].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path= os.path.join(
        output_dir, 
        f"training_curve_n{n_numbers}_spt{samples_per_train}.png",
    )
    plt.savefig(plot_path, dpi=120)
    plt.close(fig)
    print(f"Loss curve saved:: {plot_path}")

def log_training_run(
    cfg: dict,
    train_loss_history: list,
    sigma_history: list,
    epoch_history: list,
):
    """Append a training-run summary to the text log."""
    log_path= cfg.get("log_file", "Report/training_log.txt")
    BML.ensure_dir(os.path.dirname(log_path))

    with open(log_path, "a") as f:
        f.write(
            f"n_numbers={cfg['n_numbers']}\t"
            f"epsilon={cfg.get('epsilon')}\t"
            f"sigma_lr={cfg.get('sigma_lr')}\t"
            f"batch_size={cfg.get('batch_size')}\t"
            f"samples_per_train={cfg.get('samples_per_train', cfg.get('samples_per_num_train'))}\t"
            f"noise_type={cfg.get('noise_type')}\t"
            f"epochs_run={len(epoch_history)}\t"
            f"best_loss={min(train_loss_history):.7f}\t"
            f"final_sigma={sigma_history[-1]:.7f}\n"
        )


def train(cfg: dict, save_plot: bool= True):
    """Train a Direct permutation model using the provided config
    
    Args:
        cfg: flat config dict (from load_config)
        save_plot: whether to save the loss curve PNG
    
    Returns:
        model: trained BML.Direct_Permutation  instance
        train_loss_history: list[float]
        epoch_history: list[int]
        sigma_history: list[float]
    """
    set_seed(cfg.get("seed", 42))

    BML.ensure_dir(cfg.get("model_dir", "Model_pkls"))
    BML.ensure_dir(cfg.get("reports_dir", "Reports"))

    # Build training data
    train_set= BML_ops.uniform_ordered_sample(
        n_lists=cfg["batch_size"],
        n_numbers=cfg["n_numbers"],
        prob_inc=cfg["prob_inc"],
        min_range=0.0,
        max_range=1.0,
    )

    # Build Model
    model= BML.Direct_Permutation(cfg)
    device= "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print(f"BML Training")
    print(f"n_numbers         :{cfg['n_numbers']}")
    print(f"batch-size        :{cfg['batch_size']}")
    print(f"samples_per_train :{cfg.get('samples_per_train', cfg.get('samples_per_num_train'))}")
    print(f"max epochs:       :{device}")
    print("=" * 60)

    # train
    train_loss_history, epoch_history, sigma_history= model.train_model(train_set)

    print(f"\nTraining complete.")
    print(f"Epochs run   :{len(epoch_history)}")
    print(f"Best L2 loss :{min(train_loss_history):.7f}")
    print(f"Final sigma  :{sigma_history[-1]:.7f}")

    log_training_run(cfg, train_loss_history, sigma_history, epoch_history)

    # Loss curve: optional
    if save_plot:
        n= cfg["n_numbers"]
        spt= cfg.get("samples_per_train", cfg.get("samples_per_num_train", 5))
        save_loss_plot(
            train_loss_history,
            sigma_history,
            cfg.get("reports_dir", "Reports"),
            n,
            spt,
        )
    
    return model, train_loss_history, epoch_history, sigma_history


def main(argv=None):
    args= parse_args(argv)

    if not os.path.exists(args.config):
        print(f"[Error] Config not found: {args.config}")

    cfg= load_config(args.config)

    if args.n_numbers is not None: cfg["n_numbers"] = args.n_numbers
    if args.n_epochs is not None: cfg["n_epochs"] = args.n_epochs
    if args.batch_size is not None: cfg["seed"] = args.batch_size
    if args.seed is not None: cfg["seed"] = args.seed

    train(cfg, save_plot= not args.no_plot)


if __name__ == "__main__":
    main()

