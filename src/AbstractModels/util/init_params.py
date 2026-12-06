from torch import nn

from SNN.Layers import Neuron

from SNN.models.classification.LeNet5 import ITLIFLeNet5
from SNN.models.classification.VGG import LIFVGGSNN
from SNN.models.classification.ResNet import ITLIFResNet34, LNMResNet19
from SNN.models.classification.Spikformer import LNMCIFARDVSSpikformer, LNMCIFARSpikformer, LIFCIFARSpikformer, LIFCIFARDVSSpikformer, ImageNetSpikformer, OTSCIFARSpikformer
from SNN.models.classification.QKFormer import OTSCIFARQKFormer
from SNN.models.classification import LNMSequentialCIFARNet, LIFSequentialCIFARNet, LNMpsMNISTNet

from SNN.LearnableMembrane import LearnableMembrane

def split_weights(net: nn.Module):
    """split network weights into to categlories,
    one are weights in conv layer and linear layer,
    others are other learnable paramters(conv bias, 
    bn weights, bn bias, linear bias)

    Args:
        net: network architecture
    
    Returns:
        a dictionary of params splite into to categlories
    """

    # return net.parameters()

    decay = []
    no_decay = []
    learnable_dynamics = []

    for m in net.modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
            decay.append(m.weight)

            if m.bias is not None:
                no_decay.append(m.bias)
        elif isinstance(m, LearnableMembrane):
            if hasattr(m, 'weight'):
                learnable_dynamics.append(m.weight)
            if hasattr(m, 'bias') and m.bias is not None:
                learnable_dynamics.append(m.bias)
        elif isinstance(m, Neuron):
            if hasattr(m, 'init_var'):
                no_decay.append(m.init_var)
            if hasattr(m, 'init_sigma'):
                no_decay.append(m.init_sigma)
            if hasattr(m, 'w_jump'):
                no_decay.append(m.w_jump)
            if hasattr(m, 'fire_ratio'):
                learnable_dynamics.append(m.fire_ratio)
            if hasattr(m, 'mean'):
                learnable_dynamics.append(m.mean)
            if hasattr(m, 'std'):
                learnable_dynamics.append(m.std)
        else:
            if hasattr(m, 'weight'):
                no_decay.append(m.weight)
            if hasattr(m, 'bias'):
                no_decay.append(m.bias)
        
    assert len(list(net.parameters())) == len(decay) + len(no_decay) + len(learnable_dynamics)

    if isinstance(net, (LIFVGGSNN, ITLIFResNet34, LNMResNet19)):
        print("Using learnable dynamics lr 1e-2")
        learnable_dynamics_lr = 1e-2
    elif isinstance(net, (OTSCIFARQKFormer, OTSCIFARSpikformer, LNMCIFARSpikformer, LNMCIFARDVSSpikformer, LIFCIFARSpikformer, LIFCIFARDVSSpikformer, ImageNetSpikformer)):
        print("Using learnable dynamics lr 1e-3")
        learnable_dynamics_lr = 1e-3
    elif isinstance(net, (LNMSequentialCIFARNet, LIFSequentialCIFARNet)):
        print("Using learnable dynamics lr 1e-2")
        learnable_dynamics_lr = 1e-2
    elif isinstance(net, (LNMpsMNISTNet, ITLIFLeNet5)):
        print("Using learnable dynamics lr 1e-4")
        learnable_dynamics_lr = 1e-3
    else:
        learnable_dynamics_lr = 1e-1

    return [
        dict(params=decay), 
        dict(params=no_decay, weight_decay=0), 
        dict(params=learnable_dynamics, weight_decay=0.0, lr=learnable_dynamics_lr)
    ]
