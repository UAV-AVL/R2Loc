"""R2Loc: Raster-and-Ray metric pose regression with visual-conditioned geometry fusion.

The network retains a pretrained two-view transformer backbone and introduces
asymmetric metric-raster and calibrated-ray geometry at the decoder interface:
  visual token -> scalar gate
  physical geometry -> geometry adapter
  fused token = visual token + gate * geometry token

A metric pose head predicts planar position and full SO(3) orientation.
"""
from __future__ import annotations

import torch

from .backbone import Reloc3rRelpose
from .raster_geometry import map_metric_xy
from .geometry_fusion import (
    MapGeometryAdapter,
    CameraGeometryAdapter,
    VisualScalarGate,
)
from .pose_head import MetricMapPoseHead


class R2Loc(Reloc3rRelpose):
    def __init__(self, camera_lambda: float = 200.0, gate_init: float = 0.5, **kwargs):
        super().__init__(**kwargs)

        # Geometry lives in decoder token space. The visual encoder remains untouched.
        self.map_geometry_adapter = MapGeometryAdapter(2, self.dec_embed_dim)
        self.camera_geometry_adapter = CameraGeometryAdapter(
            self.dec_embed_dim, lambda_scale=camera_lambda
        )

        # One interpretable scalar gate per token and per branch.
        self.map_gate = VisualScalarGate(self.dec_embed_dim, gate_init)
        self.camera_gate = VisualScalarGate(self.dec_embed_dim, gate_init)

        self.map_pose_head = MetricMapPoseHead(self)
        self.camera_lambda = float(camera_lambda)
        self.gate_init = float(gate_init)
        self.requires_grad_(False)
        super().train(False)

    def train(self, mode=True):
        """This distribution exposes inference only."""
        if mode:
            raise RuntimeError("This package supports inference only. Training is not included.")
        return super().train(False)

    def _decoder_with_gated_geometry(
        self,
        f1,
        pos1,
        f2,
        pos2,
        map_xy_m,
        K,
        patch_size,
    ):
        # Keep the same first element exposed to the downstream head as Reloc3r.
        final_output = [(f1, f2)]

        # Original Reloc3r encoder -> decoder projection.
        z1_vis = self.decoder_embed(f1)
        z2_vis = self.decoder_embed(f2)

        # Construct geometric features.
        g_map = self.map_geometry_adapter(map_xy_m, z1_vis)
        g_cam = self.camera_geometry_adapter(pos2, K, patch_size, z2_vis)

        # Predict visual-conditioned geometry weights.
        a_map = self.map_gate(z1_vis)
        a_cam = self.camera_gate(z2_vis)

        z1 = z1_vis + a_map * g_map
        z2 = z2_vis + a_cam * g_cam

        # Original Reloc3r decoder blocks are unchanged after fusion.
        state = (z1, z2)
        for blk in self.dec_blocks:
            new1, _ = blk(state[0], state[1], pos1, pos2)
            new2, _ = blk(state[1], state[0], pos2, pos1)
            state = (new1, new2)
            final_output.append(state)

        final_output[-1] = tuple(map(self.dec_norm, final_output[-1]))
        return zip(*final_output)

    @torch.inference_mode()
    def forward(
        self,
        view1,
        view2,
    ):
        if "K" not in view2:
            raise KeyError("view2 (UAV) requires processed camera intrinsics 'K'")
        if "map_J" not in view1:
            raise KeyError("view1 (map) requires processed pixel-to-meter matrix 'map_J'")

        (shape1, shape2), (f1, f2), (pos1, pos2) = self._encoder(view1, view2)
        patch_size = self.patch_embed.patch_size

        # Construct metric coordinates at the reference patch centers.
        map_xy_m = map_metric_xy(pos1, shape1, patch_size, view1["map_J"])

        _, uav_decoder = self._decoder_with_gated_geometry(
            f1=f1,
            pos1=pos1,
            f2=f2,
            pos2=pos2,
            map_xy_m=map_xy_m,
            K=view2["K"],
            patch_size=patch_size,
        )
        return self.map_pose_head(uav_decoder, view2["img"].shape[-2:])
