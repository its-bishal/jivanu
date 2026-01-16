""" 
Bipartite Matching Loss:-
Used in models like Detection Transformers(DETR) 
To match predicted objects with ground truth objects for bounding box and class prediction.
Uses Hungarian algorithm to find optimal assignment between a fixed-sized set of predictions 
and the ground truth targets, minimizing a combined cost.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class BML(nn.Module):
    def __init__(self, delta):
        self.delta= delta
        
        
