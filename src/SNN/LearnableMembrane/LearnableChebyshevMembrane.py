import torch
import torch.nn as nn

from .LearnableMembrane import LearnableMembrane

class LearnableChebyshevMembrane(LearnableMembrane):
    def __init__(self, poly_degree: int = 5):
        """
        A learnable Chebyshev polynomial membrane update function for SNNs.
        Args:
            poly_degree (int): Highest degree of the Chebyshev polynomial (default: 5).
            beta (float): Initial coefficient for T1(x) = x.
        """
        super().__init__()
        assert poly_degree >= 1, "Polynomial degree must be at least 1"

        self.poly_degree = poly_degree
        self.weight = self.init_weight(poly_degree)

    def init_weight(self, poly_degree: int):
        weight = torch.zeros(poly_degree + 1, dtype=torch.float32)

        for i in range(1, poly_degree + 1):
            weight[i] = torch.randn(1, dtype=torch.float32) * (0.5 ** i)

        return nn.Parameter(weight, requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            if x.min() < -1 or x.max() > 1:
                x = (x - x.min()) / (x.max() - x.min()) * 2 - 1  # Scale x to [-1, 1]
        elif x.dim() == 4:
            x_min = x.amin(dim=(0, 2, 3), keepdim=True)
            x_max = x.amax(dim=(0, 2, 3), keepdim=True)

            # scale only if any channel strays outside [-1, 1]
            if torch.any(x_min < -1) or torch.any(x_max > 1):
                denom = x_max - x_min                        # avoid division-by-zero
                denom[denom == 0] = 1
                x = (x - x_min) / denom * 2 - 1
                        

        return chebyshev_eval(x, self.weight)

    @torch.no_grad()
    def plot(self, x: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if x is None:
            # Generate a range of x values if not provided
            x = torch.linspace(-1, 1, 100)
        y = self.forward(x)
        return x.view(-1, 1), y.view(-1, 1)

    def print_parameters(self):
        print("Chebyshev Coefficients:")
        for i, coeff in enumerate(self.weight):
            sign = "+" if coeff.item() >= 0 else "-"
            print(f" {sign} {coeff.abs().item():0.4f}T_{i}(u(t))", end="")
        print("")

    def get_parameters(self):
        params = ""
        for i, coeff in enumerate(self.weight):
            sign = "+" if coeff.item() >= 0 else "-"
            params += f" {sign} {coeff.abs().item():0.4f}T_{i}(u(t))"
        return params.strip()


# @torch.jit.script
# def chebyshev_eval(x: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
#     """
#     Evaluate f(x) = sum_i coeffs[i] * T_i(x) using Clenshaw's algorithm.
#     Args:
#         x: tensor of input values in [-1, 1]
#         coeffs: Chebyshev coefficients (1D tensor of length N+1)
#     Returns:
#         Tensor of same shape as x, with evaluated polynomial.
#     """
#     N = coeffs.size(0) - 1
#     b_kplus1 = torch.zeros_like(x)
#     b_kplus2 = torch.zeros_like(x)

#     for k in range(N, 0, -1):
#         b_k = 2 * x * b_kplus1 - b_kplus2 + coeffs[k]
#         b_kplus2 = b_kplus1
#         b_kplus1 = b_k

#     return x * b_kplus1 - b_kplus2 + coeffs[0]

@torch.jit.script
def chebyshev_eval(x: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
    # Evaluate a Chebyshev series sum_i c_i * T_i(x)
    T_prev = torch.ones_like(x)         # T_0(x)
    T_curr = x.clone()                  # T_1(x)
    out = coeffs[0] * T_prev
    if coeffs.size(0) > 1:
        out += coeffs[1] * T_curr

    for i in range(2, coeffs.size(0)):
        T_next = 2 * x * T_curr - T_prev  # recurrence: T_n = 2xT_{n-1} - T_{n-2}
        out += coeffs[i] * T_next
        T_prev, T_curr = T_curr, T_next

    return out