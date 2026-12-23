"""Reloc3r checkpoint tensor structure for the unused original pose head.

Adapted from Reloc3r and MaRePo. See docs/credits.md for source attribution.
"""
import torch.nn as nn
from ..pose_head import ResConvBlock


class PoseHead(nn.Module):
    """Preserve keys from the original backbone without another prediction API."""
    def __init__(self, net, num_resconv_block=2):
        super().__init__()
        self.patch_size = net.patch_embed.patch_size[0]
        width = 4 * self.patch_size ** 2
        self.proj = nn.Linear(net.dec_embed_dim, width)
        self.res_conv = nn.ModuleList([ResConvBlock(width, width) for _ in range(num_resconv_block)])
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.more_mlps = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.fc_t = nn.Linear(width, 3)
        self.fc_rot = nn.Linear(width, 9)
