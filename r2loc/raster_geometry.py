"""Metric raster-coordinate utilities for R2Loc.

UAV branch geometry is handled separately by calibrated camera-ray encoding.
Map branch: reference-local patch coordinates in raw meters.

No log scale and no map yaw / North direction are encoded.
"""
import torch
from torch import nn


def patch_centers(pos, patch_size):
    """pos [B,N,2] in (row,col) -> patch centers [B,N,2] in (u,v) pixels."""
    ph, pw = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
    return torch.stack(
        ((pos[..., 1].float() + 0.5) * pw,
         (pos[..., 0].float() + 0.5) * ph),
        dim=-1,
    )


def map_axis_scales(map_J):
    """Return raw reference-local metric scales (m/pixel) without map orientation.

    map_J [...,2,2] maps processed reference pixel displacements to dataset-local
    metric XY. Column norms are invariant to a global rotation of that metric frame.
    """
    if map_J.ndim == 2:
        map_J = map_J.unsqueeze(0)
    if map_J.ndim != 3 or map_J.shape[-2:] != (2, 2):
        raise ValueError(f"map_J must be [B,2,2] or [2,2], got {tuple(map_J.shape)}")
    J = map_J.to(dtype=torch.float32)
    s_u = torch.linalg.vector_norm(J[..., :, 0], dim=-1)
    s_v = torch.linalg.vector_norm(J[..., :, 1], dim=-1)
    return torch.stack((s_u, s_v), dim=-1)


def map_metric_xy(pos, image_shape, patch_size, map_J):
    """Reference-local patch-center coordinates in raw meters.

    q_j^m = [s_u * (u_j-W/2), s_v * (v_j-H/2)].

    No log transform, no fixed-scale normalization, and no orientation/yaw from
    map_J is used.
    """
    uv = patch_centers(pos, patch_size)
    hw = image_shape.to(device=uv.device, dtype=torch.float32)
    if hw.ndim == 1:
        hw = hw.unsqueeze(0)
    if hw.shape[0] != uv.shape[0] or hw.shape[-1] != 2:
        raise ValueError(
            f"image_shape must be [B,2] matching batch; got {tuple(hw.shape)}"
        )
    wh = torch.stack((hw[:, 1], hw[:, 0]), dim=-1)
    delta_px = uv - wh[:, None, :] * 0.5
    scales = map_axis_scales(map_J).to(device=uv.device)
    if scales.shape[0] != uv.shape[0]:
        if scales.shape[0] == 1:
            scales = scales.expand(uv.shape[0], -1)
        else:
            raise ValueError("map_J batch dimension does not match image batch")
    return delta_px * scales[:, None, :]


class GeometricTokenEmbedding(nn.Module):
    """Residual geometric token embedding used by R2Loc."""
    def __init__(self, in_dim, embed_dim, initial_scale=0.01):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.scale = nn.Parameter(torch.tensor(float(initial_scale)))

    def forward(self, features, coords):
        return features + self.scale * self.mlp(coords).to(features.dtype)
