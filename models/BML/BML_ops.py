import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import kendalltau
import torch
# Linear Assignment Problem using Jonker-Volgenant algorithm
from lapjv import lapjv

def uniform_ordered_sample(n_lists, n_numbers, prob_inc, min_range, max_range):
    """
    Samples uniform random numbers, return sorted lists and indices of their original values
    Returns a 2D tensor of n_lists lists and n_numbers sorted in the [0,1] interval, each of them haing n_number elements.

    Args:
    n_lists (int): number of lists to be sorted
    n_numbers (int): number of elements in the permutation
    prob_inc (float): probability that a list of numbers will be sorted in increasing order

    Returns:
    ordered (2D float with shape [n_lists, n_numbers]): sorted lists of numbers
    random (2D float with shape [n_lists, n_numbers]): uniform random numbers
    permutations (2D int tensor with shape [n_list, n_numbers]): row[i] satisfies ordered[i, permutations[i]= ransom[i,:]
    """


    random= (torch.empty(n_lists, n_numbers).uniform_(min_range, max_range))
    random= random.type(torch.float32)

    ordered, permutations= torch.sort(random, descending=True)
    return (ordered, random, permutations)


def permutation_sample(n_permutations, n_objects):
    """
    Sample of batch of permutations from the uniform distribution
    Returns a sample of n_permutations of n_objects indices

    param n_permutations(int): number of permutations to sample
    param n_objects(int): number of elements in oermutations; the embedding scores

    Returns:
    permutations(2D integer with shape [n_permutations, n_objects], where each row is a permutation of range(n_obejcts))
    """
    pre_permutation= torch.empty(n_permutations, n_objects).uniform_(0, 1)
    _, permutations= torch.topk(pre_permutation, k= n_objects) # return top k elements, and their indices
    return permutations


def batch_split_permutation(batch_split, permutations):
    """
    Scrambles a batch of objects based on permutations
    
    Args:
    param batch_split: 3D tensor with shape [batch_size, n_objects, object_size] of splitted objects
    param permutations: 2D integer tensor with shape [batch_size, n_objects] of permutations,
        so that permutations[n] is a permutation of range(n_objects)
    
    Returns:
    pem_batch_split: A 3D tensor with same shape as batch_split, 
        so that perm_batch_split[n, j, :] = batch_split[n, perm[n,j], :]
    """
    batch_size= permutations.size()[0]
    n_objects= permutations.size()[1]

    permutations= permutations.view(batch_size, n_objects, -1)
    perm_batch_split= torch.gather(batch_split, 1, permutations)
    return perm_batch_split

def list_to_matrix(permlist):
    """
    Converts a batch of permutations to its matrix form
    Args:
    permlist: 2D tensor of permutations of shpae [batch_size, n_objects] so that 
        permlist[n] is a permutation of range(n_objects)
    
    Returns:
    eye: 3D tensor of permutations permmat of shape [batch_size, n_objects, n_objects] 
    so that permmat[n, :, :] is a permutation of the identity matrix, with permmat[n, i, permlist[n, i]]=1
    """
    n_objects= permlist.size()[1]
    eye= np.eye(n_objects)[permlist]
    eye= torch.tensor(eye, dtype=torch.int32)
    return eye

def mat_to_list(permmat):
    """
    Converts a batch of permutations to its enumeration(list) form
    
    Args:
    permmat: 3D tensor of permutations of shape [batch_size, n_objects, n_objects] so that 
    permmat[n, :, :] is a perrmutation of the identity matrix. If input is 2D, it is reshaped to 3d with batch_size 1.
    
    Returns:
    argmax: 2D tensor of permutations permlist, where permlist[n,i] is the index of th eonly non zero entry in permmat[n, i, :]
    """
    batch_size= permmat.size()[0]
    n_objects= permmat.size()[1]
    permmat= permmat.view(-1, n_objects, n_objects)

    _, argmax= torch.max(permmat, dim=2, keepdim=True)
    argmax= argmax.view(batch_size, n_objects)
    return argmax

def invert_permutation(permlist):
    """
    Inverts  batch of permutations
    
    Args:
    permlist: 2D integer tensor of permutations permlist of shape [batch_size, n_objects] so that
    permlist[n] is a perrmutation of range(n_objects)
    Returns: 2D tensor of permutations permlist, where permlist[n, i] is the index of only non-zero entry in permmat[n, i, :]
    """
    return mat_to_list(torch.transpose(list_to_matrix(permlist), 1, 2))

def hungarian_matching(matrix_batch):
    """
    Solves a matching problem for a batch of matrices
    
    Args:
    matrix_batch: 3D tensor with shape [batch_size, N, N]. If 2D, the input is reshaped to 3D with batch_size 1
    
    Returns:
    permlist: 2D integer tensor of permutations with shape [batch_size, N] so that permlist[n, :] is the perrmutation of range(N)
    that solves the problem max_P sum_i, j M_i, j P_i, j with M= matrix_batch[n, :, :]
    """
    def hungarian(x):
        if x.ndim == 2:
            x= np.reshape(x, [1, x.shape[0], x.shape[1]])
        sol= np.zeros((x.shape[0], x.shape[1]), dtype=np.int32)
        lap_sol= np.zeros((x.shape[0], x.shape[1]), dtype=np.int32)
        for i in range(x.shape[0]):
            # sol[i, :]= linear_sum_assignment(-x[i, :])[1].astype(np.int32)
            lap_sol[i, :] = lapjv(-x[i, :])[0].astype(np.int32)
        
        return lap_sol
    
    lap_permlist= hungarian(matrix_batch.detach().cpu().numpy())
    lap_permlist= torch.from_numpy(lap_permlist)
    return lap_permlist

def kendall_tau(batch_perm1, batch_perm2):
    """
    Wraps kendalltau function
    
    Args:
    batch_perm1, batchPerm2: 2D tensor with shape [batch_size, N]
    
    Returns: A list of kendall distances between each of the elements of the batch.
    """

    def kendalLtau_batch(x, y):
        if x.ndiim == 1:
            x= np.reshape(x, [1, x.shape[0]])
        if y.ndim == 1:
            y= np.reshape(y, [1, y.shape[0]])
        kendall= np.zeros((x.shape[0], 1), dtype=np.float32)
        for i in range(x.shape[0]):
            kendall[i, :] = kendalltau(x[i, :], y[i, :])[0]
        return kendall
    
    listkendall= kendalLtau_batch(batch_perm1.numpy(), batch_perm2.numpy())
    listkendall= torch.from_numpy(listkendall)
    return listkendall

