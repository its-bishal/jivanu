
import torch
import torch.nn as nn
from models.BML import BML_ops
from utils.utils import _to_float


class L2SortingLoss(nn.Module):
    """
    Mean Squared Error between the ground-truth sorted sequence and
    the seauence recovered by applyng the predicted permutation to the input
    
    Args:
        reduction (str): 'mean' | 'sum' | 'none'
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
        """
        Returns:
            loss (scalar or tensor depending on reduction)
        """
        recovered= BML_ops.batch_split_permutation(random.unsqueeze(-1), pred_permutation).unsqueeze(-1)
        
        recovered= _to_float(recovered)
        ordered= _to_float(ordered)

        diff= ordered - recovered
        l2= diff * diff

        if self.reduction == "mean":
            return l2.mean()
        elif self.reduction == "sum":
            return l2.sum()
        return l2

