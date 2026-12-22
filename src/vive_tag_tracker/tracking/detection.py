"""Top AprilTag decoding and planar IPPE pose estimation primitives."""

import cv2
import numpy as np

from ..core.geometry import angle


def detector():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.errorCorrectionRate = 0.0  # do not silently accept corrected bit patterns
    return cv2.aruco.ArucoDetector(dictionary, params)


def project(points, T, K):
    rv = cv2.Rodrigues(T[:3, :3])[0]
    return cv2.projectPoints(np.asarray(points, float), rv, T[:3, 3], K, None)[0].reshape(-1, 2)


def solve_device(observed, tags, K, thresholds, previous=None):
    """Each observed entry is (ID, canonical TL/TR/BR/BL image corners)."""
    if not observed:
        return None, {"reason": "no_usable_tags"}
    if len(observed) != 1:
        return None, {"reason": "expected_one_top_tag"}
    tag_id, corners = observed[0]
    obj = np.asarray(tags[tag_id]["corners_device_m"], dtype=float)
    img = np.asarray(corners, dtype=float)
    candidates = []
    result = cv2.solvePnPGeneric(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
    for rv, tv in zip(result[1], result[2]):
        pose = np.eye(4)
        pose[:3, :3] = cv2.Rodrigues(rv)[0]
        pose[:3, 3] = tv.ravel()
        candidates.append(pose)
    fits = []
    for initial in candidates:
        rv = cv2.Rodrigues(initial[:3, :3])[0]
        tv = initial[:3, 3].reshape(3, 1).copy()
        rv, tv = cv2.solvePnPRefineLM(obj, img, K, None, rv, tv)
        pose = np.eye(4)
        pose[:3, :3] = cv2.Rodrigues(rv)[0]
        pose[:3, 3] = tv.ravel()
        if np.any((obj @ pose[:3, :3].T + pose[:3, 3])[:, 2] <= 0):
            continue
        rms = float(np.sqrt(np.mean(np.sum((project(obj, pose, K) - img) ** 2, axis=1))))
        if rms > thresholds["max_reprojection_px"]:
            continue
        if any(
            np.linalg.norm(pose[:3, 3] - fit["T"][:3, 3]) < 1e-5
            and angle(pose[:3, :3], fit["T"][:3, :3]) < 0.01
            for fit in fits
        ):
            continue
        fits.append({"T": pose, "rms": rms})
    if not fits:
        return None, {"reason": "pnp_or_reprojection_failed"}
    fits.sort(key=lambda v: v["rms"])
    best = fits[0]
    rivals = [
        v
        for v in fits[1:]
        if v["rms"] - best["rms"] < thresholds["ambiguity_margin_px"]
        and angle(v["T"][:3, :3], best["T"][:3, :3]) > 5
    ]
    if rivals:
        if previous is None:
            return None, {"reason": "planar_ambiguity", "rms_px": best["rms"]}
        options = [best] + rivals
        consistent = [
            v
            for v in options
            if angle(previous[:3, :3], v["T"][:3, :3]) <= thresholds["temporal_rotation_deg"]
            and np.linalg.norm(previous[:3, 3] - v["T"][:3, 3])
            <= thresholds["temporal_translation_m"]
        ]
        if len(consistent) != 1:
            return None, {"reason": "unresolved_temporal_ambiguity"}
        best = consistent[0]
    if previous is not None and (
        angle(previous[:3, :3], best["T"][:3, :3]) > thresholds["temporal_rotation_deg"]
        or np.linalg.norm(previous[:3, 3] - best["T"][:3, 3]) > thresholds["temporal_translation_m"]
    ):
        return None, {"reason": "temporal_outlier"}
    return best["T"], {"reason": "accepted", "rms_px": best["rms"], "tag_ids": [tag_id]}
