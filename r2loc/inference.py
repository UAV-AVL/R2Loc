"""Checkpoint loading, calibrated preprocessing, and single-pair inference."""
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from .model import R2Loc
from .rotations import decode_rotation

INPUT_HW = (384, 512)


def read_rgb(image):
    """Read an already oriented, undistorted image as RGB uint8."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            rgb = np.asarray(opened.convert("RGB"))
    elif isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"))
    else:
        rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Images must be RGB uint8 arrays with shape [H,W,3]")
    if min(rgb.shape[:2]) <= 0:
        raise ValueError("Images must be nonempty")
    return np.array(rgb, copy=True)


def validate_calibration(K, map_J):
    K = np.asarray(K, dtype=np.float64)
    J = np.asarray(map_J, dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError("K must be a finite 3x3 intrinsic matrix")
    if (min(K[0, 0], K[1, 1]) <= 0 or not np.allclose(K[2], [0., 0., 1.])
            or abs(K[0, 1]) > 1e-8 or abs(K[1, 0]) > 1e-8):
        raise ValueError("This checkpoint expects positive focal lengths and zero skew")
    if J.shape != (2, 2) or not np.isfinite(J).all() or abs(np.linalg.det(J)) < 1e-12:
        raise ValueError("map_J must be a finite invertible 2x2 meters-per-pixel matrix")
    norms = np.linalg.norm(J, axis=0)
    if abs(np.dot(J[:, 0], J[:, 1])) > 1e-5 * norms.prod():
        raise ValueError("Rectify sheared map axes to an orthogonal raster before inference")
    return K, J


def prepare_pair(reference, query, K, map_J, device):
    """Resize full images to 512x384 and update K and map_J consistently.

    Calibration follows the existing evaluation's scale-coordinate convention.
    There is no crop, yaw alignment, color normalization, or hidden GT input.
    """
    reference, query = read_rgb(reference), read_rgb(query)
    K, J = validate_calibration(K, map_J)
    H, W = INPUT_HW
    rh, rw = reference.shape[:2]
    qh, qw = query.shape[:2]
    Aq = np.diag([W / qw, H / qh, 1.])
    Am = np.diag([W / rw, H / rh])
    K_new, J_new = Aq @ K, J @ np.linalg.inv(Am)
    ref = cv2.resize(reference, (W, H), interpolation=cv2.INTER_AREA)
    qry = cv2.resize(query, (W, H), interpolation=cv2.INTER_AREA)

    def tensor(rgb):
        return torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0).to(device) / 255.

    shape = torch.tensor([[H, W]], device=device, dtype=torch.int32)
    view_map = dict(img=tensor(ref), map_J=torch.tensor(J_new, device=device, dtype=torch.float32)[None], true_shape=shape)
    view_query = dict(img=tensor(qry), K=torch.tensor(K_new, device=device, dtype=torch.float32)[None], true_shape=shape)
    return view_map, view_query, dict(
        K=K_new, map_J=J_new, reference_original_hw=[rh, rw],
        query_original_hw=[qh, qw], reference_scale=[W / rw, H / rh],
        reference_rgb=ref, query_rgb=qry,
    )


class R2LocPredictor:
    """Single-pair inference with the original trained model architecture."""

    def __init__(self, model, device, amp=False):
        self.device = torch.device(device)
        if amp and self.device.type != "cuda":
            raise ValueError("FP16 autocast requires a CUDA device")
        self.model = model.to(self.device).eval().requires_grad_(False)
        self.amp = bool(amp)

    @classmethod
    def from_checkpoint(cls, checkpoint, device="cuda", amp=False):
        """Load the released .pt checkpoint with strict tensor-key validation."""
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        payload = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        options = {}
        if "model" in payload:
            state = payload["model"]
            options = payload.get("config", {}).get("model", {})
        else:
            state = payload
        if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
            raise ValueError("Expected a tensor state dictionary or a checkpoint with a 'model' entry")
        if state and all(k.startswith("module.") for k in state):
            state = {k[7:]: v for k, v in state.items()}
        with torch.device("meta"):
            model = R2Loc(camera_lambda=float(options.get("camera_lambda", 200.)),
                          gate_init=float(options.get("gate_init", .5)))
        model.load_state_dict(state, strict=True, assign=True)
        return cls(model, device, amp)

    @torch.inference_mode()
    def predict(self, reference, query, K, map_J, *, rotation_convention,
                enu_to_map=None, map_center_xy=None):
        """Predict metric raster-local XY and decoded map-to-camera rotation.

        K belongs to the supplied query image. map_J maps supplied reference
        pixel displacements to metric map XY. Positions are relative to the
        image center, positive toward raster right/down. Rotation conventions
        are explicit because the existing checkpoint uses dataset adapters.
        """
        # Validate convention and basis before running the expensive backbone.
        decode_rotation(np.eye(3), rotation_convention, enu_to_map)
        reference_view, query_view, info = prepare_pair(reference, query, K, map_J, self.device)
        context = torch.autocast("cuda", dtype=torch.float16) if self.amp else nullcontext()
        with context:
            prediction = self.model(reference_view, query_view)
        xy = prediction["xy_m"][0].float().cpu().numpy().astype(np.float64)
        raw_R = prediction["R_w2c"][0].float().cpu().numpy().astype(np.float64)
        if not np.isfinite(xy).all() or not np.isfinite(raw_R).all():
            raise RuntimeError("The model produced a nonfinite pose")
        R = decode_rotation(raw_R, rotation_convention, enu_to_map)
        H, W = INPUT_HW
        delta_uv = xy / np.linalg.norm(info["map_J"], axis=0)
        uv = np.array([W / 2., H / 2.]) + delta_uv
        uv_original = uv / info["reference_scale"]
        result = dict(
            xy_raster_m=xy.tolist(), R_map_to_camera=R.tolist(),
            raw_rotation_label=raw_R.tolist(), rotation_convention=rotation_convention,
            reference_uv=uv_original.tolist(), processed_reference_uv=uv.tolist(),
            reference_original_hw=info["reference_original_hw"],
            query_original_hw=info["query_original_hw"], processed_hw=list(INPUT_HW),
            processed_K=info["K"].tolist(), processed_map_J=info["map_J"].tolist(),
            position_axes="reference raster right, down, relative to raster center",
            rotation_axes="declared metric map basis to OpenCV camera right, down, forward",
            precision="fp16 autocast" if self.amp else "float32",
        )
        if map_center_xy is not None:
            center = np.asarray(map_center_xy, dtype=np.float64)
            if center.shape != (2,) or not np.isfinite(center).all():
                raise ValueError("map_center_xy must contain two finite metric coordinates")
            result["xy_map_m"] = (center + info["map_J"] @ delta_uv).tolist()
        return result
