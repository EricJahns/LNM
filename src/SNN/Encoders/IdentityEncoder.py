from torch import nn

class IdentityEncoder(nn.Module):
    def __init__(
        self,
        **kwargs
    ):
        super(IdentityEncoder, self).__init__()

    def forward(self, x):
        return x