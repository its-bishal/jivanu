
import torch
import numpy as np



def set_seed(seed:int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_float(t: torch.Tensor) -> torch.Tensor:
    return t.to(dtype=torch.float32)


def aggregate(all_metrics: list[dict]) -> dict:
    keys= all_metrics[0].keys()
    return {k: float(np.mean([m[k] for m in all_metrics])) for k in keys}


# Proportion wrong metric
def proportion_wrong(pred_perm: torch.Tensor, gt_perm: torch.Tensor) -> torch.Tensor:
    """
    Fraction of individual position predictions that are wrong.
    Non-differentiable - use only logging / evaluation.
    """
    diff= _to_float(torch.abs(pred_perm - gt_perm))
    return -torch.mean(torch.sign(-diff))


def proportion_any_wrong(pred_perm: torch.Tensor, gt_perm: torch.Tensor) -> torch.Tensor:
    """
    Fraction of sequences with at least one wrong position.
    Non- differentiable - use only logging / evaluation.
    """
    diff= _to_float(torch.abs(pred_perm - gt_perm))
    return -torch.mean(torch.sign(-torch.sum(diff, dim=1)))

