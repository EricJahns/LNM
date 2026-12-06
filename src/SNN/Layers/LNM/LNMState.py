from recordclass import RecordClass

import torch

class LNMState(RecordClass):
    """State of a feed forward LIF neuron

    Parameters:
        v (torch.Tensor): membrane potential
        w (torch.Tensor): adaptive weight (if applicable)
    """
    v: torch.Tensor
    w: torch.Tensor