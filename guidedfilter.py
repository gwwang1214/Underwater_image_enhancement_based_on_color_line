import numpy as np
import torch
from boxfilter import boxfilter

def guidedfilter(I, p, r, eps):
    """Guided filter implementation
    
    Args:
        I: Guidance image (gray-scale/single channel)
        p: Filtering input image (gray-scale/single channel)
        r: Local window radius
        eps: Regularization parameter
    
    Returns:
        q: Filtered output
    """
    # Check if GPU is available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Convert to PyTorch tensors if needed
    is_numpy = False
    if isinstance(I, np.ndarray):
        is_numpy = True
        I = torch.from_numpy(I).to(device)
        p = torch.from_numpy(p).to(device)
    
    hei, wid = I.shape
    N = boxfilter(torch.ones((hei, wid), device=device), r)
    
    mean_I = boxfilter(I, r) / N
    mean_p = boxfilter(p, r) / N
    mean_Ip = boxfilter(I * p, r) / N
    
    # Covariance of (I, p) in each local patch
    cov_Ip = mean_Ip - mean_I * mean_p
    
    mean_II = boxfilter(I * I, r) / N
    var_I = mean_II - mean_I * mean_I
    
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    
    mean_a = boxfilter(a, r) / N
    mean_b = boxfilter(b, r) / N
    
    q = mean_a * I + mean_b
    
    # Convert back to numpy array if input was numpy array
    if is_numpy:
        q = q.cpu().numpy()
    
    return q