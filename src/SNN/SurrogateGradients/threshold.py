from .AsymRectangle import asym_rectangle_fn
from .Triangle import triangle_fn

from norse.torch.functional.threshold import threshold as norse_threshold

import torch

def threshold(x: torch.Tensor, method: str = "rectangle", alpha: float | tuple[float, float] = 1.0) -> torch.Tensor:
    if method in ["heaviside", "super", "circ", "heavi_erfc"]:
        if isinstance(alpha, tuple):
            raise ValueError(f"Alpha must be a scalar value for method {method}, not a tuple")
        return norse_threshold(x, method=method, alpha=alpha)
    elif method == "rectangle":
        return asym_rectangle_fn(x, alpha)
    elif method == "triangle":
        return triangle_fn(x, alpha)
    else:
        raise NotImplementedError(f"Threshold method {method} not implemented.")
    

    
