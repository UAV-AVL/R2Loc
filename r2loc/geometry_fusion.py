"""Geometry adapters and visual-conditioned scalar gates for R2Loc.

The adapters encode raster coordinates and camera rays. Separate visual gates
weight their contribution through z_fused = z_visual + gate * g_geometry.
"""
from __future__ import annotations

import math

import torch
from torch import nn


def _patch_hw(patch_size):
    if isinstance(patch_size, int):
        return int(patch_size), int(patch_size)
    if isinstance(patch_size, (tuple, list)) and len(patch_size) == 2:
        return int(patch_size[0]), int(patch_size[1])
    raise ValueError(f"Unsupported patch_size: {patch_size!r}")


class VisualScalarGate(nn.Module):
    """One interpretable scalar gate per visual token.

    gate = sigmoid(Linear(LayerNorm(z_visual)))

    LayerNorm is non-affine, so the only learnable gate parameters are one
    linear vector plus one bias. Zero initialization yields gate=0.5 exactly.
    """

    def __init__(self, dim: int, init_probability: float = 0.5):
        super().__init__()
        dim = int(dim)
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        p = float(init_probability)
        if not (0.0 < p < 1.0):
            raise ValueError("init_probability must be strictly between 0 and 1")

        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.proj = nn.Linear(dim, 1, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, math.log(p / (1.0 - p)))

    def forward(self, visual_tokens: torch.Tensor) -> torch.Tensor:
        if visual_tokens.ndim != 3:
            raise ValueError(
                f"visual_tokens must be [B,N,D], got {tuple(visual_tokens.shape)}"
            )
        return torch.sigmoid(self.proj(self.norm(visual_tokens)))


class MapGeometryAdapter(nn.Module):
    """Embed local metric coordinates in decoder feature space."""

    def __init__(
        self,
        coord_dim: int,
        out_dim: int,
    ):
        super().__init__()
        from .raster_geometry import GeometricTokenEmbedding
        self.coord_dim = int(coord_dim)
        self.out_dim = int(out_dim)
        self.embedding = GeometricTokenEmbedding(self.coord_dim, self.out_dim)

    def forward(
        self,
        metric_xy: torch.Tensor,
        reference_tokens: torch.Tensor,
    ) -> torch.Tensor:
        if metric_xy.ndim != 3 or metric_xy.shape[-1] != self.coord_dim:
            raise ValueError(
                f"metric_xy must be [B,N,{self.coord_dim}], got {tuple(metric_xy.shape)}"
            )
        if reference_tokens.ndim != 3 or reference_tokens.shape[-1] != self.out_dim:
            raise ValueError(
                f"reference_tokens must be [B,N,{self.out_dim}], "
                f"got {tuple(reference_tokens.shape)}"
            )
        if metric_xy.shape[:2] != reference_tokens.shape[:2]:
            raise ValueError("metric_xy and reference_tokens must share B,N")

        zeros = torch.zeros_like(reference_tokens)
        geometry = self.embedding(zeros, metric_xy)
        if geometry.shape != reference_tokens.shape:
            raise RuntimeError(
                "GeometricTokenEmbedding returned an incompatible shape: "
                f"{tuple(geometry.shape)} vs {tuple(reference_tokens.shape)}"
            )
        return geometry


def camera_patch_center_fourier_pe(
    pos: torch.Tensor,
    K: torch.Tensor,
    patch_size,
    embed_dim: int,
    lambda_scale: float = 200.0,
) -> torch.Tensor:
    """MaRePo-style camera-ray Fourier encoding at Reloc3r patch centers.

    Token (row,col) is represented by the center of its image patch:
        u = (col + 0.5) * patch_width
        v = (row + 0.5) * patch_height

    Camera rays:
        x = lambda * (u - cx) / fx
        y = lambda * (v - cy) / fy

    The sinusoidal frequency layout follows the public MaRePo implementation.
    For Reloc3r stride 16, lambda=200 preserves the same lambda*stride product
    as MaRePo's lambda=400 at stride 8.
    """
    d = int(embed_dim)
    if d <= 0 or d % 4 != 0:
        raise ValueError(f"embed_dim must be positive and divisible by 4, got {d}")
    if pos.ndim != 3 or pos.shape[-1] != 2:
        raise ValueError(f"pos must be [B,N,2], got {tuple(pos.shape)}")

    ph, pw = _patch_hw(patch_size)
    p = pos.to(dtype=torch.float32)

    if K.ndim == 2:
        K = K.unsqueeze(0)
    if K.ndim != 3 or K.shape[-2:] != (3, 3):
        raise ValueError(f"K must be [B,3,3] or [3,3], got {tuple(K.shape)}")
    if K.shape[0] == 1 and p.shape[0] != 1:
        K = K.expand(p.shape[0], -1, -1)
    if K.shape[0] != p.shape[0]:
        raise ValueError("K batch dimension does not match token batch")

    Kf = K.to(device=p.device, dtype=torch.float32)
    fx = Kf[:, 0, 0][:, None]
    fy = Kf[:, 1, 1][:, None]
    cx = Kf[:, 0, 2][:, None]
    cy = Kf[:, 1, 2][:, None]
    if torch.any(fx == 0) or torch.any(fy == 0):
        raise ValueError("Invalid K: focal length must be non-zero")

    u = (p[..., 1] + 0.5) * float(pw)
    v = (p[..., 0] + 0.5) * float(ph)
    x_ray = float(lambda_scale) * (u - cx) / fx
    y_ray = float(lambda_scale) * (v - cy) / fy

    div_term = torch.exp(
        torch.arange(0, d // 2, 2, device=p.device, dtype=torch.float32)
        * (-math.log(10000.0) / float(d // 2))
    )

    phase_x = x_ray[..., None] * div_term
    phase_y = y_ray[..., None] * div_term
    pe = torch.empty((p.shape[0], p.shape[1], d), device=p.device, dtype=torch.float32)
    pe[..., 0::4] = torch.sin(phase_x)
    pe[..., 1::4] = torch.cos(phase_x)
    pe[..., 2::4] = torch.sin(phase_y)
    pe[..., 3::4] = torch.cos(phase_y)
    return pe


class CameraGeometryAdapter(nn.Module):
    """Parameter-free camera geometry adapter."""

    def __init__(self, embed_dim: int, lambda_scale: float = 200.0):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.lambda_scale = float(lambda_scale)
        if self.embed_dim <= 0 or self.embed_dim % 4 != 0:
            raise ValueError(
                f"embed_dim must be positive and divisible by 4, got {self.embed_dim}"
            )

    def forward(self, pos, K, patch_size, reference_tokens=None):
        pe = camera_patch_center_fourier_pe(
            pos=pos,
            K=K,
            patch_size=patch_size,
            embed_dim=self.embed_dim,
            lambda_scale=self.lambda_scale,
        )
        if reference_tokens is not None:
            if pe.shape != reference_tokens.shape:
                raise RuntimeError(
                    f"Camera PE shape {tuple(pe.shape)} does not match visual tokens "
                    f"{tuple(reference_tokens.shape)}"
                )
            pe = pe.to(dtype=reference_tokens.dtype)
        return pe
