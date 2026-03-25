
import torch
import torch.nn as nn
from models.BML import BML_ops
from utils.utils import _to_float


class PermutationLoss(nn.Module):
    """
    Soft cross-entropy between the predicted log-alpha matrix (score matrix)
    and the one-hot ground truth permutation matrix
    Encourages the model's score to assign high values to the ground truth 
    assignment positions.
    
    Args:
        reduction(str): 'mean'| 'sum' | 'none'
    """

    def __init__(self, reduction: str= "mean"):
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unkown reduction '{reduction}'")
        self.reduction= reduction
    
    def forward(
        self,
        log_alpha: torch.Tensor,
        gt_permutation: torch.Tensor,
    ) -> torch.Tensor:
        """
        Returns: 
            loss scalar (or per element tensor when reduction= None)
        """
        B, N, _= log_alpha.shape

        # ground truth permutation matrix
        gt_matrix= _to_float(BML_ops.list_to_matrix(gt_permutation))

        # row-wise log-softmax over score matrix columns
        log_probs= torch.log_softmax(log_alpha, dim= -1)

        # cross entropy: -sum pver (i. j) 0f gt * log_p
        cross_entropy= -(gt_matrix * log_probs)

        if self.reduction == "mean":
            return cross_entropy.mean()
        elif self.reduction == "sum":
            return cross_entropy.sum()
        return cross_entropy



