from dataclasses import dataclass

import numpy as np

BONES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),  # Thumb
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (8, 9),  # Index
    (0, 10),
    (10, 11),
    (11, 12),
    (12, 13),
    (13, 14),  # Middle
    (0, 15),
    (15, 16),
    (16, 17),
    (17, 18),
    (18, 19),  # Ring
    (0, 20),
    (20, 21),
    (21, 22),
    (22, 23),
    (23, 24),  # Pinky
)


@dataclass(frozen=True)
class HandExtrinsic:
    """Person-independent rigid hand-to-tag extrinsic parameters (millimeters)."""

    dy_mm: float = 90.0
    d_mcp_mm: float = 35.0


def transform_hand_to_tag(
    skel_25_raw: np.ndarray,
    is_left: bool,
    extrinsic: HandExtrinsic = HandExtrinsic(),
):
    """Rigidly map MANUS (N, 25, 3) skeleton into Tag frame without modifying bone lengths."""
    skel_25 = np.asarray(skel_25_raw, dtype=np.float64)
    e_fwd = skel_25[:, 11, :] - skel_25[:, 0, :]
    e_fwd /= np.maximum(np.linalg.norm(e_fwd, axis=1, keepdims=True), 1e-12)
    v_lat = (
        (skel_25[:, 20, :] - skel_25[:, 5, :])
        if is_left
        else (skel_25[:, 5, :] - skel_25[:, 20, :])
    )
    e_up = np.cross(e_fwd, v_lat)
    e_up /= np.maximum(np.linalg.norm(e_up, axis=1, keepdims=True), 1e-12)
    e_left = np.cross(e_up, e_fwd)

    d_mcp_m = extrinsic.d_mcp_mm / 1000.0
    dy_m = extrinsic.dy_mm / 1000.0
    p_ref = skel_25[:, 11, :] - d_mcp_m * e_fwd
    r_palm = np.stack((e_left, e_up, e_fwd), axis=1)
    pts_tag = np.einsum("nij,nkj->nki", r_palm, skel_25 - p_ref[:, None, :])
    pts_tag[:, :, 1] -= dy_m

    ref_tag = np.zeros((len(skel_25), 3), dtype=np.float64)
    ref_tag[:, 1] = -dy_m
    return pts_tag, ref_tag
