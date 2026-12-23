"""Metric planar-position and SO(3) pose head for R2Loc.

Architecture follows the public Reloc3r PoseHead pattern:
projection -> residual 1x1 conv blocks -> global average pooling -> MLP,
with a 9D rotation branch projected to SO(3) by SVD.

The position branch is an unconstrained Linear(..., 2) output in meters.

AMP policy:
The CNN/MLP path may run under autocast, but the SO(3) projection
(SVD, matrix products, determinant) is forced to float32. This preserves
the same mathematical 9D+SVD projection while avoiding unsupported /
numerically fragile fp16 linear-algebra kernels on CUDA.
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.head_skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1, 1, 0)
        )
        self.res_conv1 = nn.Conv2d(in_channels, out_channels, 1, 1, 0)
        self.res_conv2 = nn.Conv2d(out_channels, out_channels, 1, 1, 0)
        self.res_conv3 = nn.Conv2d(out_channels, out_channels, 1, 1, 0)

    def forward(self, res):
        x = F.relu(self.res_conv1(res))
        x = F.relu(self.res_conv2(x))
        x = F.relu(self.res_conv3(x))
        return self.head_skip(res) + x


class MetricMapPoseHead(nn.Module):
    def __init__(self, net, num_resconv_block=2):
        super().__init__()
        patch = net.patch_embed.patch_size
        self.patch_size = patch[0] if isinstance(patch, (tuple, list)) else int(patch)
        self.num_resconv_block = int(num_resconv_block)

        output_dim = 4 * self.patch_size ** 2
        self.proj = nn.Linear(net.dec_embed_dim, output_dim)
        self.res_conv = nn.ModuleList(
            [copy.deepcopy(ResConvBlock(output_dim, output_dim))
             for _ in range(self.num_resconv_block)]
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.more_mlps = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
        )
        self.fc_position_m = nn.Linear(output_dim, 2)
        self.fc_rot = nn.Linear(output_dim, 9)

    @staticmethod
    def svd_orthogonalize(m):
        """9D matrix -> proper SO(3), with the SVD block forced to float32."""
        device_type = m.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            m = m.float()
            if m.dim() < 3:
                m = m.reshape((-1, 3, 3))

            # Keep the same Reloc3r-style 9D + SVD construction.
            m_transpose = torch.transpose(F.normalize(m, p=2, dim=-1), -1, -2)
            u, _, v = torch.svd(m_transpose)
            vu_t = torch.matmul(v, u.transpose(-2, -1))
            det = torch.det(vu_t)

            R = torch.matmul(
                torch.cat(
                    [v[:, :, :-1], v[:, :, -1:] * det.view(-1, 1, 1)],
                    dim=2,
                ),
                u.transpose(-2, -1),
            )
        return R

    def forward(self, decout, img_shape):
        tokens = decout[-1] if isinstance(decout, (list, tuple)) else decout
        B, S, _ = tokens.shape
        H, W = int(img_shape[0]), int(img_shape[1])
        gh, gw = H // self.patch_size, W // self.patch_size
        if S != gh * gw:
            raise ValueError(
                f"Decoder token count {S} does not match grid {gh}x{gw}={gh*gw}"
            )

        feat = self.proj(tokens)
        feat = feat.transpose(-1, -2).reshape(B, -1, gh, gw)
        for block in self.res_conv:
            feat = block(feat)
        feat = self.avgpool(feat).reshape(B, -1)
        feat = self.more_mlps(feat)

        # Explicitly unbounded metric output.
        xy_m = self.fc_position_m(feat).float()

        # raw_r may be fp16 under AMP; svd_orthogonalize itself disables autocast.
        raw_r = self.fc_rot(feat).reshape(B, 3, 3)
        R_w2c = self.svd_orthogonalize(raw_r)

        return {"R_w2c": R_w2c, "xy_m": xy_m}
