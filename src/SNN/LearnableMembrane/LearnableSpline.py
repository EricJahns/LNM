from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from .LearnableMembrane import LearnableMembrane

from SNN.cuda.wrappers.CubicInterp import CubicInterp
from SNN.cuda.wrappers.LinearInterp import LinearInterp

class LearnableSpline(LearnableMembrane):
    def __init__(self, num_ctrl_points=8, order: Literal['linear', 'cubic'] = 'linear', bias: bool = False):
        """
        Learnable spline function with optional bias.
        Supports linear or cubic interpolation.

        Args:
            num_ctrl_points (int): Number of control points (≥4 for cubic).
            order (str): One of 'linear' or 'cubic'.
            bias (bool): Whether to include a trainable bias term.
        """
        super().__init__()
        assert order in ['linear', 'cubic'], f"Invalid order: {order}"
        assert num_ctrl_points >= 4 if order == 'cubic' else num_ctrl_points >= 2, "Not enough control points"
        
        self.order = order
        self.num_ctrl_points = num_ctrl_points
        self.grid_min, self.grid_max = -1.0, 1.0
        self.grid_range = self.grid_max - self.grid_min

        # Grid: fixed locations of control points
        grid = torch.linspace(self.grid_min, self.grid_max, num_ctrl_points)
        self.register_buffer("grid", grid)

        # Initialize spline values - use small random values instead of zeros for better learning
        self.weight = nn.Parameter(torch.randn(num_ctrl_points) * 0.1, requires_grad=True)

        self.bias = nn.Parameter(torch.zeros(1)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.flatten()

        # Clamp and normalize in one step
        x_clipped = x_flat.clamp(self.grid_min, self.grid_max)
        x_norm = (x_clipped - self.grid_min) / self.grid_range * (self.num_ctrl_points - 1)

        # Single interpolation call
        if self.order == 'linear':
            out = linear_interp(x_norm, self.weight)
        else:  # cubic
            out = cubic_interp(x_norm, self.weight)

        if self.bias is not None:
            out = out + self.bias

        return out.view(orig_shape)
    
    @torch.no_grad()
    def plot(self, x: torch.Tensor | None = None, num_points: int = 200) -> tuple[torch.Tensor, torch.Tensor]:
        if x is None:
            x = torch.linspace(self.grid_min, self.grid_max, num_points, device=self.weight.device)
        y = self.forward(x)
        return x.view(-1, 1).cpu(), y.view(-1, 1).cpu()

    def print_parameters(self):
        print(f"{self.order.capitalize()} spline control values:")
        print(self.weight.data)
        if self.bias is not None:
            print(f"Bias: {self.bias.item():.4f}")

@torch.compile
def linear_interp(x_norm: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    idx = torch.floor(x_norm).long()
    idx = torch.clamp(idx, 0, weights.shape[0] - 2)
    t = x_norm - idx.float()

    # Direct indexing is faster than embedding for this use case
    w0 = weights[idx]
    w1 = weights[idx + 1]

    return w0 + t * (w1 - w0)  # Equivalent to (1-t)*w0 + t*w1 but faster

@torch.compile  
def cubic_interp(x_norm: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    # Pre-compute padded weights once
    w = torch.cat([
        weights[:1].expand(2),   # replicate first value twice
        weights,
        weights[-1:].expand(2)   # replicate last value twice
    ])

    idx = torch.floor(x_norm).long() + 2  # shift for padding
    # Clamp to prevent out-of-bounds access
    idx = torch.clamp(idx, 2, w.shape[0] - 3)
    
    t = x_norm - (idx - 2).float()
    
    # Vectorized coefficient computation
    w0, w1, w2, w3 = w[idx - 1], w[idx], w[idx + 1], w[idx + 2]
    
    # Optimized Catmull-Rom computation using Horner's method
    # Original: 0.5 * ((-w0 + 3*w1 - 3*w2 + w3)*t³ + (2*w0 - 5*w1 + 4*w2 - w3)*t² + (-w0 + w2)*t + 2*w1)
    a = -w0 + 3*w1 - 3*w2 + w3
    b = 2*w0 - 5*w1 + 4*w2 - w3  
    c = -w0 + w2
    d = 2*w1
    
    return 0.5 * (((a * t + b) * t + c) * t + d)