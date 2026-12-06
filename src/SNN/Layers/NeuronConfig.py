from typing import NamedTuple

class NeuronConfig(NamedTuple):
    """
    Configuration for a neuron.
    
    Attributes:
    - timesteps (float): Time step for the neuron.
    - poly_degree (int): Polynomial degree for the neuron.
    """

    timesteps: int = 1
    poly_degree: int = 3