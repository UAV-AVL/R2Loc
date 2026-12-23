"""Decode the published checkpoint's explicitly selected label convention."""
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

CONVENTIONS = ("anyvisloc", "dji_legacy", "native")
NED_TO_ENU = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
CV_TO_FRD = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
LEGACY_FLIP = np.diag([1., -1., -1.])


def nearest_so3(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Rotation must be a finite 3x3 matrix")
    u, _, vt = np.linalg.svd(matrix)
    return u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt


def decode_rotation(raw, convention, enu_to_map=None):
    """Return a map-to-OpenCV rotation without any query ground-truth pose.

    ``anyvisloc`` decodes legacy Euler labels to an ENU map frame.
    The convention is chosen from the data adapter, never prediction quality.
    """
    if convention not in CONVENTIONS:
        raise ValueError(f"Choose a rotation convention from {CONVENTIONS}")
    raw = nearest_so3(raw)
    if convention == "native":
        if enu_to_map is not None:
            raise ValueError("enu_to_map applies only to dji_legacy")
        return raw
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
        yaw, tilt, roll = Rotation.from_matrix((LEGACY_FLIP @ raw).T).as_euler(
            "ZYX", degrees=True
        )
    body = Rotation.from_euler("ZYX", [yaw, tilt - 90., roll], degrees=True).as_matrix()
    camera_to_enu = NED_TO_ENU @ body @ CV_TO_FRD
    if convention == "anyvisloc":
        if enu_to_map is not None:
            raise ValueError("Use dji_legacy when supplying enu_to_map")
        return camera_to_enu.T
    if enu_to_map is None:
        raise ValueError("dji_legacy requires the known reference ENU-to-map rotation")
    basis = np.asarray(enu_to_map, dtype=np.float64)
    if (basis.shape != (3, 3) or not np.isfinite(basis).all()
            or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(basis), 1., atol=1e-6)):
        raise ValueError("enu_to_map must be a proper 3x3 rotation")
    return (basis @ camera_to_enu).T
