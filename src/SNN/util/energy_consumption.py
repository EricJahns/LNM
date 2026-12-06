import torch
from torch import nn
from torch.utils.data import DataLoader
from typing import List, Dict, Optional, Tuple

from SNN.Layers import Neuron, LIF, LNM


E_M = 3.1e-12   # MAC operation (multiply-accumulate) in neuromorphic hardware
E_AC  = 0.1e-12   # accumulation operation (addition)
E_MEM = 5e-12     # SRAM read access per weight (on-chip memory)
E_SPIKE = 2e-13   # spike generation and routing energy

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------
# MAIN ENTRY
# ---------------------------------------------------------
def approximate_energy_consumption(
    model: nn.Module,
    dataset: DataLoader,
    timesteps: int,
    spike_rates: Optional[List[float]] = None,
    is_imagenet: bool = False,
    is_lnm: bool = False
) -> Dict[str, float]:
    """
    Approximate energy consumption of an SNN on neuromorphic hardware.
    
    Args:
        model: The SNN model to analyze
        dataset: DataLoader for input data
        timesteps: Number of timesteps for temporal simulation
        spike_rates: Pre-computed spike rates (optional)
        is_imagenet: Whether the dataset is ImageNet format
        batch_size: Batch size for energy calculation
        
    Returns:
        Dictionary containing detailed energy breakdown
    """
    layer_info = _calculate_layer_ops(model, dataset, is_imagenet, is_lnm)

    energy_breakdown = _sum_energy(layer_info, spike_rates, timesteps)

    return energy_breakdown

# ---------------------------------------------------------
# ENERGY AGGREGATION
# ---------------------------------------------------------
# ---------------------------------------------------------
# ENERGY AGGREGATION (FIXED)
# ---------------------------------------------------------
def _sum_energy(layer_info: List[Dict], spike_rates: List[float], timesteps: int) -> Dict[str, float]:
    """
    Calculate total energy consumption across all layers with corrected spike/weight counting.
    """
    energy_breakdown = {
        "compute": 0.0,
        "memory": 0.0,
        "spike": 0.0,
        "total": 0.0
    }
    
    spk_idx = 0

    for entry in layer_info:
        mac = entry["mac"]
        ac  = entry["ac"]
        weight_count = entry["weights"]
        is_spiking = entry["spiking"]
        n_neurons = entry.get("n_neurons", None)  # optional, for spiking layers

        if is_spiking:
            rate = spike_rates[spk_idx]
            spk_idx += 1

            # Number of spikes per timestep
            n_spikes = rate * n_neurons

            # Energy per timestep
            compute_energy = (mac * E_M + ac * E_AC) * rate
            memory_energy = weight_count * E_MEM * rate
            spike_energy = n_spikes * E_SPIKE

            # Total energy = timesteps × per-step energy
            energy_breakdown["compute"] += timesteps * compute_energy
            energy_breakdown["memory"] += timesteps * memory_energy
            energy_breakdown["spike"] += timesteps * spike_energy
        else:
            # Non-spiking layers: compute once per batch
            compute_energy = mac * E_M + ac * E_AC
            memory_energy = weight_count * E_MEM
            spike_energy = 0.0

            energy_breakdown["compute"] += compute_energy
            energy_breakdown["memory"] += memory_energy
            energy_breakdown["spike"] += spike_energy

    energy_breakdown["total"] = (
        energy_breakdown["compute"] +
        energy_breakdown["memory"] +
        energy_breakdown["spike"]
    )
    
    return energy_breakdown

# ---------------------------------------------------------
# LAYER OP COUNTS
# ---------------------------------------------------------
def _calculate_layer_ops(model: nn.Module, dataloader: DataLoader, is_imagenet: bool, is_lnm: bool) -> List[Dict]:
    """
    Calculate operation counts for each layer via forward hooks.
    
    Returns list of dictionaries with:
    - mac: Number of multiply-accumulate operations
    - ac: Number of accumulation operations
    - weights: Number of weight parameters accessed
    - spiking: Whether layer is event-driven (spiking)
    """
    layer_info = []
    seen_layers = set()

    def hook(module, input, output):
        x = input[0] if isinstance(input, (tuple, list)) else input
        
        # Skip if input is None
        if x is None:
            return

        entry = dict(mac=0, ac=0, weights=0, spiking=False)

        # -------- CONVOLUTIONAL AND LINEAR LAYERS --------
        if isinstance(module, nn.Conv2d):
            # For Conv2d: MAC = output_elements × kernel_ops_per_output
            _, in_ch, h_in, w_in = x.shape
            out_ch = module.out_channels
            k_h, k_w = module.kernel_size
            
            # Calculate output spatial dimensions
            h_out = (h_in + 2 * module.padding[0] - module.dilation[0] * (k_h - 1) - 1) // module.stride[0] + 1
            w_out = (w_in + 2 * module.padding[1] - module.dilation[1] * (k_w - 1) - 1) // module.stride[1] + 1
            
            # MACs = output_spatial × output_channels × (kernel_size × input_channels)
            mac_per_output = k_h * k_w * in_ch
            total_outputs = out_ch * h_out * w_out
            
            entry["mac"] = total_outputs * mac_per_output
            entry["ac"] = total_outputs * (mac_per_output - 1)  # accumulations = MACs - 1 per output
            entry["weights"] = out_ch * in_ch * k_h * k_w
            
            if module.bias is not None:
                entry["ac"] += total_outputs  # bias addition

        elif isinstance(module, (nn.Linear, nn.LazyLinear)):
            # For Linear: MAC = output_features × input_features
            in_features = x.shape[-1]
            out_features = module.out_features
            
            entry["mac"] = out_features * in_features
            entry["ac"] = out_features * (in_features - 1)
            entry["weights"] = in_features * out_features
            
            if module.bias is not None:
                entry["ac"] += out_features

        # -------- SPIKING NEURON LAYERS --------
        elif isinstance(module, LIF) or (not is_lnm and isinstance(module, LNM)):
            if hasattr(module, "layer") and module.layer in seen_layers:
                return
            if hasattr(module, "layer"):
                seen_layers.add(module.layer)

            n_neurons = x[0].numel()
            entry["mac"] = n_neurons  # tau_mem_inv * v
            entry["ac"] = 2 * n_neurons  # v + tau*v + input
            entry["weights"] = n_neurons  # one weight per neuron per spike (simplified)
            entry["spiking"] = True
            entry["n_neurons"] = n_neurons

        elif isinstance(module, LNM):
            if hasattr(module, "layer") and module.layer in seen_layers:
                return
            if hasattr(module, "layer"):
                seen_layers.add(module.layer)

            d = module.update.poly_degree
            n_neurons = x[0].numel()
            entry["mac"] = d * n_neurons
            entry["ac"] = (d - 1 + 2) * n_neurons
            entry["weights"] = d * n_neurons  # only polynomial coefficients per neuron
            entry["spiking"] = True
            entry["n_neurons"] = n_neurons

        else:
            return  # Skip other layer types

        layer_info.append(entry)

    # Register hooks for all modules
    hooks = [m.register_forward_hook(hook) for m in model.modules()]

    model.to(DEVICE).eval()

    # Run one forward pass to trigger hooks
    with torch.no_grad():
        if is_imagenet:
            for batch in dataloader:
                x = batch["image"].float().to(DEVICE)
                model(x)
                break
        else:
            for x, _ in dataloader:
                x = x.float().to(DEVICE)
                model(x)
                break

    # Clean up hooks
    for h in hooks:
        h.remove()

    return layer_info


# ---------------------------------------------------------
# UTILITY FUNCTIONS
# ---------------------------------------------------------
def format_energy(energy_joules: float) -> str:
    """Format energy in human-readable units."""
    if energy_joules >= 1:
        return f"{energy_joules:.4f} J"
    elif energy_joules >= 1e-3:
        return f"{energy_joules * 1e3:.4f} mJ"
    elif energy_joules >= 1e-6:
        return f"{energy_joules * 1e6:.4f} µJ"
    elif energy_joules >= 1e-9:
        return f"{energy_joules * 1e9:.4f} nJ"
    else:
        return f"{energy_joules * 1e12:.4f} pJ"


def print_energy_summary(energy_breakdown: Dict[str, float]) -> None:
    """
    Print a formatted summary of energy consumption.
    
    Args:
        energy_breakdown: Dictionary with energy components
    """
    print("\n" + "=" * 60)
    print("ENERGY CONSUMPTION SUMMARY")
    print("=" * 60)
    
    total = energy_breakdown["total"]
    compute = energy_breakdown["compute"]
    memory = energy_breakdown["memory"]
    spike = energy_breakdown["spike"]
    
    print(f"Total Energy:     {format_energy(total)}")
    print(f"  Compute:        {format_energy(compute)} ({100*compute/total:.1f}%)")
    print(f"  Memory Access:  {format_energy(memory)} ({100*memory/total:.1f}%)")
    print(f"  Spike Routing:  {format_energy(spike)} ({100*spike/total:.1f}%)")
    print("=" * 60 + "\n")
