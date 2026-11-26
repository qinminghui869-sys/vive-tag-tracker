"""Fit fixed B on a separate calibration recording, with a held-out validation split."""

import copy

import numpy as np

from .config import save_json, signature, validate
from .dataset import binding, stream
from .geometry import angle, robust_mean


def fit_installation(source_matrices, device_matrices):
    if len(source_matrices) < 12:
        raise ValueError("At least 12 synchronized poses per device are required")
    S, V = np.asarray(source_matrices), np.asarray(device_matrices)
    rotations = angle(S[0, :3, :3], S[:, :3, :3])
    # At least two non-collinear rotation directions, not a static single-frame fit.
    from scipy.spatial.transform import Rotation

    rv = Rotation.from_matrix(S[0, :3, :3].T @ S[:, :3, :3]).as_rotvec()
    spread = np.linalg.svd(rv - rv.mean(axis=0), compute_uv=False)
    if rotations.max() < 20 or spread[1] < 0.1:
        raise ValueError("Insufficient multi-axis calibration motion")
    values = np.linalg.inv(S) @ V
    held = np.arange(len(S)) % 4 == 0
    train = values[~held]
    B = robust_mean(train)
    for _ in range(3):
        good = (np.linalg.norm(train[:, :3, 3] - B[:3, 3], axis=1) < 0.03) & (
            angle(B[:3, :3], train[:, :3, :3]) < 8
        )
        if good.sum() < 6:
            raise ValueError("Too few consistent calibration samples")
        B = robust_mean(train[good])
    predicted = S[held] @ B
    pos = np.linalg.norm(predicted[:, :3, 3] - V[held, :3, 3], axis=1)
    rot = angle(predicted[:, :3, :3], V[held, :3, :3])
    report = {
        "training_inliers": int(good.sum()),
        "heldout_count": int(held.sum()),
        "heldout_position_p95_m": float(np.percentile(pos, 95)),
        "heldout_rotation_p95_deg": float(np.percentile(rot, 95)),
    }
    report["passed"] = (
        report["heldout_position_p95_m"] <= 0.02 and report["heldout_rotation_p95_deg"] <= 5
    )
    if not report["passed"]:
        raise ValueError(f"Installation calibration validation failed: {report}")
    return B, report


def calibrate(episode, config, observations, output):
    validate(config, measured=True)
    if observations["diagnostic"] or observations["config_sha256"] != signature(config):
        raise ValueError(
            "Calibration requires observations generated from this measured configuration"
        )
    if observations["input"] != binding(episode):
        raise ValueError("Calibration observations do not match current source files")
    result = copy.deepcopy(config)
    report = {}
    for side in ["left", "right"]:
        rows = [v for v in observations["observations"] if v["side"] == side]
        source = stream(episode, side, config)
        S, status, _, segments = source.sample([r["timestamp"] for r in rows])
        good = np.isin(status, ["source", "interpolated"])
        if len(np.unique(segments[good])) != 1:
            raise ValueError("Use a calibration recording without tracking resets")
        V = np.array([r["V_world"] for r in rows])
        B, report[side] = fit_installation(S[good], V[good])
        result["devices"][side]["B_source_device"] = B.tolist()
        result["devices"][side]["calibration_verified"] = True
    result["calibration_evidence"] = {"input": observations["input"], "report": report}
    save_json(output, result)
    return {"output": str(output), "report": report}
