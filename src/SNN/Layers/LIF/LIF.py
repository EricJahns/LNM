from ..NeuronConfig import NeuronConfig
from ..Neuron import Neuron

from ..LNM.LNMParameters import LNMParameters
from ..LNM.LNMState import LNMState


from SNN.SurrogateGradients import threshold

import torch

class LIF(Neuron):
    """
    Leaky Integrate-and-Fire (LIF) neuron model.
    Implementation based on spiking-jelly's LIFNode
    """
    def __init__(
        self,
        p: LNMParameters = LNMParameters(), 
        config: NeuronConfig = NeuronConfig()
    ):
        super(LIF, self).__init__()
        self.p = p
        self.config = config 

        self.window = compute_window(self.p.tau_mem_inv, self.p.v_th)

    def forward(self, input_spikes: torch.Tensor, state: LNMState | None) -> tuple[torch.Tensor, LNMState]:
        if state is None:
            state = self.initial_state(input_spikes)

        # Membrane potential update
        v_in: torch.Tensor = state.v - self.p.tau_mem_inv * state.v + input_spikes

        # Compute the surrogate spike with gradient
        z_new = threshold(v_in - self.p.v_th, self.p.method, self.window)
        v_new = torch.where(z_new > 0, self.p.v_reset, v_in)

        self.updates_spikes(z_new.sum().item(), total = input_spikes.numel())

        return z_new, LNMState(v_new)

    def initial_state(self, input_tensor: torch.Tensor):
        return LNMState(
            v=torch.full_like(
                input_tensor,
                self.p.v_reset.item(),
                device=input_tensor.device,
                dtype=input_tensor.dtype,
                requires_grad=True,
            )
        )

@torch.jit.script
def compute_window(beta: torch.Tensor, v_th: torch.Tensor) -> torch.Tensor:
    return v_th*torch.sqrt(1 + torch.pow(beta, 2))