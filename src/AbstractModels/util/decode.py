import torch

def decode_mean(x: torch.Tensor) -> torch.Tensor:
    """
    Decode the mean of the tensor.

    Args:
        x (torch.Tensor): The input tensor.
    
    Returns:    
        torch.Tensor: The mean of the input.
    """
    return torch.mean(x, 0)