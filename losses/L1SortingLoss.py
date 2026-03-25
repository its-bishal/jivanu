
import torch
import torch.nn as nn
from models.BML import BML_ops
from utils.utils import _to_float


class L1SortingLoss(nn.Module):
    """
    Mean absolute error between the ground-truth sorted sequence and
    the sequence recovered by applying predicted permutation to input
    
    Args:
        reduction(str): 'mean' | 'sum' |'none'
    """

    def __init__(self, reduction: str= "mean"):
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unknown reduction '{reduction}'")
        self.reduction= reduction
    
    def forward(
            self,
            ordered: torch.Tensor,
            random: torch.Tensor,
            pred_permutation: torch.Tensor,
    ) -> torch.Tensor:
        recovered= BML_ops.batch_split_permutation(random.unsqueeze(-1), pred_permutation).squeeze(-1)

        recovered= _to_float(recovered)
        ordered= _to_float(ordered)

        l1= torch.abs(ordered - recovered)

        if self.reduction == "mean":
            return l1.mean()
        elif self.reduction == "sum":
            return l1.sum()
        return l1
    