
import torch
import torch.nn as nn
from models.BML import BML_ops
from utils.utils import _to_float
from L2SortingLoss import L2SortingLoss
from PermutationLoss import PermutationLoss

class CombinedSortingLoss(nn.Module):
    """
    Combines ranking and sorting objectives to handle class imbalance and priotize high-quality 
    predictoins (like IOU). It ranks positive samples above negative samples (ranking) and orders 
    positives based on their continuos localization.

    Weighted combination of L2SortingLoss and PermutationLoss
        total = lambda_l2 * L2 + lambda_perm * PermutationCE
    
    Args:
        lambda_l2 (float): weight for L2 sorting loss
        lambda_perm (float): weight for permutation corss-entropy loss
        reduction (str): 'mean' | 'sum'
    """

    def __init__(
        self,
        lambda_l2: float= 1.0,
        lambda_perm: float= 0.1,
        reduction: str= "mean"
        ):
        super().__init__()
        self.lambda_l2= lambda_l2
        self.lambda_perm= lambda_perm
        self.l2_loss= L2SortingLoss(reduction)
        self.perm_loss= PermutationLoss(reduction)

    def forward(
        self,
        ordered: torch.Tensor,
        random: torch.Tensor,
        pred_permutation: torch.Tensor,
        log_alpha: torch.Tensor,
        gt_permutation: torch.Tensor,
    ) -> dict:
        """
        Returns:
            dict with keys: total, l2, perm
        """
        l2= self.l2_loss(ordered, random, pred_permutation)
        perm= self.perm_loss(log_alpha, gt_permutation)
        total= self.lambda_l2 * l2 + self.lambda_perm * perm
        return {"total": total, "l2": l2, "perm": perm}
