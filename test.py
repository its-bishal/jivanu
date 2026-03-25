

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
from utils.utils import set_seed, aggregate


def parse_args(argv=None):
    parser= argparse.ArgumentParser(description="BML test script")
    parser.add_argument("--config", type=str, default="pipeline.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pkl checkpoint")
    parser.add_argument("--test_set_size", type=int, default=None, help="Number of test sequences to evaluate")
    parser.add_argument("--verbose", action="store_true", help="Print per-sample metrics")
    parser.add_argument("--no_log", action="store_true", help="Do not write results to the test log file")

    return parser.parse_args(argv)


def load_model(cfg: dict, checkpoint_path: str | None = None) -> BML.Direct_Permutation:
    """Build a direct permutation model and load the specified checkpoint.
    """
    n= cfg["n_numbers"]
    spt= cfg.get("samples_per_train". cfg.get("samples_per_num_train", 5))

    if checkpoint_path is None:
        checkpoint_path = os.path.join(
            BML.trained_model_path,
            f"{n}_{spt}_best_state_dict.pkl",
        )

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Run train.py or main.py --mode train first."
        )
    
    model= BML.Direct_Permutation(cfg)
    model.perm_encoder.load_state_dict(
        torch.load(checkpoint_path, map_location="cpu")
    )
    model.perm_encoder.eval()
    print(f"Loaded checkpoint: {checkpoint_path}")
    return model

def evaluate_sample(
    model: BML.Direct_Permutation,
    cfg: dict,
    verbose: bool= False,
    sample_idx: int= 0,
) -> dict:
    """Generate one test sequence and evaluate the model on it.
    Return a dict of scalar metric values.
    """
    test_set= BML_ops.uniform_ordered_sample(
        n_lists=1,
        n_numbers= cfg["n_numbers"],
        prob_inc= cfg.get("prob_inc", 1.0),
        min_range= cfg.get("min_range_test", 0.0),
        max_range= cfg.get("max_range_test", 1.0),
    )
    ordered, random, perms= test_set

    l2_loss, l1_loss, pw, paw, kt= model.evaluate(
        ordered, random, perms, samples_per_num=1
    )

    metrics= {
        "l2_loss": torch.mean(l2_loss).item(),
        "l1_loss": torch.mean(l1_loss).item(),
        "prop_wrong": pw.item() if torch.is_tensor(pw) else float(pw),
        "prop_any_wrong": paw.item() if torch.is_tensor(paw) else float(paw),
        "Kendall_tau": float(kt),
    }

    if verbose:
        print(f"\n  Sample{sample_idx + 1 :>.4d}")
        print(f"    ordered: {ordered.numpy().flatten()}")
        print(f"    random: {random.numpy().flatten()}")
        print(f"    gt_perm: {perms.numpy().flatten()}")
        for k, v in metrics.items():
            print(f"{k:<20: {v:.6f}}")

    return metrics

def log_test_results(cfg: dict, metrics: dict):
    """Append aggregate test metrics to the test log file."""
    log_path = cfg.get("test_log_file", "Reports/Direct_bipartite_matching_signal-to-noise_log.txt")
    BML.ensure_dir(os.path.dirname(log_path))

    row = "\t".join([
        str(cfg.get("n_numbers")),
        str(cfg.get("epsilon")),
        str(cfg.get("sigma_lr")),
        str(cfg.get("batch_size")),
        str(cfg.get("samples_per_train", cfg.get("samples_per_num_train"))),
        str(cfg.get("train_noise_factor")),
        str(cfg.get("noise_type")),
        f"{metrics['prop_wrong']:.5f}",
        f"{metrics['prop_any_wrong']:.5f}",
        f"{metrics['kendall_tau']:.5f}",
    ]) + "\n"

    with open(log_path, "a") as f:
        f.write(row)
    print(f"\nResults logged → {log_path}")


def print_summary(metrics: dict, test_set_size: int):
    print("\n" + "=" * 60)
    print(f"  Evaluation Summary  (n_samples = {test_set_size})")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k:<22} {v:.6f}")
    print("=" * 60)


def test(
    cfg: dict,
    checkpoint_path: str | None= None,
    test_set_size: int | None= None,
    verbose: bool= False,
    write_log: bool= True,
) -> dict:
    """Evaluate a trained a BML model.
    
    Args:
        cfg: flat config dict
        checkpoint_path: optional path override for the .pkl checkpoint
        test_set_size: number of test samples
        verbose: print per sample details
        write_log: append results to the test log file
    
    Returns:
        dict of aggregate metrics
    """
    if test_set_size is None:
        test_set_size= cfg.get("test_set_size", 1)
    
    model= load_model(cfg, checkpoint_path)

    print(f"\nEvaluating on {test_set_size} test sequence(s)...")
    all_metrics= [
        evaluate_sample(model, cfg, verbose, sample_idx=i)
        for i in range(test_set_size)
    ]

    agg= aggregate(all_metrics)
    print_summary(agg, test_set_size)

    if write_log:
        log_test_results(cfg, agg)

    return agg

def main(argv=None):
    args= parse_args(argv)
    
    if not os.path.exists(args.config):
        print(f"[Error] config not found: {args.config}")
        sys.exit(1)
    
    cfg= load_config(args.config)

    if args.test_set_size is not None:
        cfg["test_set_size"] = args.test_set_size

    try:
        test(
            cfg,
            checkpoint_path= args.checkpoint,
            verbose= args.verbose,
            write_log= not args.no_log,
        )
    except FileExistsError as e:
        print(f"[Error] {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()


    