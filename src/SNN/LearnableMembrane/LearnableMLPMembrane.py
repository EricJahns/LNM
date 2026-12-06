import torch
import torch.nn as nn

from .LearnableMembrane import LearnableMembrane

class LearnableMLPMembrane(LearnableMembrane):
    def __init__(self, hidden_dim: int = 8):
        """
        A learnable polynomial membrane update function for SNNs.
        Args:
            poly_degree (int): Highest degree of the polynomial (default: 3).
            beta (float): Initial value for the coefficient of x^1 (default: 1.0).
        """
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(1, hidden_dim, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x_in = x.view(-1, 1)
        out = self.model(x_in)
        out = out.view(shape)
        return out
    
    @torch.no_grad()
    def plot(self, x: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if x is None:
            # Generate a range of x values if not provided
            x = torch.linspace(-1, 1, 100)
        y = self.forward(x)

        return x.view(-1, 1), y.view(-1, 1)
    
    def print_parameters(self):
        print("MLP Parameters:")
        for name, param in self.model.named_parameters():
            print(f"{name}: {param.data.numpy()}")