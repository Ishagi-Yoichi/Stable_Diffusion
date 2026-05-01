import torch
from decoder import VAE_AttentionBlock, VAR_ResidualBlock
from torch import nn
from torch.nn import functional as F


class VAE_Encoder(nn.Sequential):
    def __init__(self):
        super().__init__(
            # (Batch_size, channel, height, width) --> (Batch_size, 128, height, width)
            nn.Conv2d(3, 128, kernel_size=3, padding=1),
            # (Batch_sie, 18, height, width) --> (Batch_sie, 18, height, width)
            VAR_ResidualBlock(128, 128),
            # (Batch_sie, 18, height, width) --> (Batch_sie, 18, height, width)
            VAR_ResidualBlock(128, 128),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=0),
        )
