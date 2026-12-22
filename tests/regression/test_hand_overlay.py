import numpy as np
from scipy.spatial.transform import Rotation

from vive_tag_tracker.cli import main
from vive_tag_tracker.geometry import angle
from vive_tag_tracker.hand_overlay import (
    ContinuousPoseStream,
    HandExtrinsic,
    fit_episode_trajectories,
    project_ds,
    rays_ds,
    transform_hand_to_tag,
)


def _make_pose_series(times: np.ndarray, pos_fn, rot_fn) -> np.ndarray:
    out = np.zeros((len(times), 6), dtype=np.float64)
    for i, t in enumerate(times):
        out[i, :3] = pos_fn(t)
        out[i, 3:] = Rotation.from_rotvec(rot_fn(t)).as_euler("xyz", degrees=True)
    return out


def test_double_sphere_projection_round_trip():
    intrinsics = [-0.188, 0.621, 594.0, 660.0, 955.0, 598.0]
    uv = np.array([[955.0, 598.0], [400.0, 1000.0], [1200.0, 900.0], [1800.0, 300.0]])
    rays = rays_ds(uv, intrinsics)
    reproj, valid = project_ds(rays * 0.5, intrinsics)
    assert np.all(valid)
    assert np.max(np.abs(reproj - uv)) < 1e-6


def test_universal_hand_extrinsic_preserves_raw_bone_lengths():
    # Synthetic 25-node hand with arbitrary MANUS bone lengths (middle phalanx = 115 mm)
    skel = np.zeros((3, 25, 3), dtype=np.float64)
    skel[:, 5] = [0.030, -0.015, 0.0]  # Index CMC
    skel[:, 20] = [0.025, 0.025, 0.0]  # Pinky CMC
    skel[:, 10] = [0.028, 0.002, 0.0]  # Middle CMC
    skel[:, 11] = [0.105, 0.005, 0.0]  # Middle MCP
    skel[:, 12] = [0.155, 0.005, 0.0]  # Middle PIP (+50 mm)
    skel[:, 13] = [0.190, 0.005, 0.0]  # Middle DIP (+35 mm)
    skel[:, 14] = [0.220, 0.005, 0.0]  # Middle Tip (+30 mm => total 115 mm)

    ext = HandExtrinsic(dy_mm=90.0, d_mcp_mm=35.0)
    pts_tag, ref_tag = transform_hand_to_tag(skel, is_left=True, extrinsic=ext)

    # Strict rigid transform: all raw MANUS bone lengths must be preserved 1:1
    raw_mid_len = (
        np.linalg.norm(skel[0, 12] - skel[0, 11])
        + np.linalg.norm(skel[0, 13] - skel[0, 12])
        + np.linalg.norm(skel[0, 14] - skel[0, 13])
    )
    out_mid_len = (
        np.linalg.norm(pts_tag[0, 12] - pts_tag[0, 11])
        + np.linalg.norm(pts_tag[0, 13] - pts_tag[0, 12])
        + np.linalg.norm(pts_tag[0, 14] - pts_tag[0, 13])
    )
    assert np.isclose(out_mid_len, raw_mid_len, atol=1e-12)
    assert np.isclose(
        np.linalg.norm(pts_tag[0, 20] - pts_tag[0, 5]),
        np.linalg.norm(skel[0, 20] - skel[0, 5]),
        atol=1e-12,
    )
    # Middle_MCP must sit at [0, -dy, +d_mcp] = [0, -0.090, +0.035] in Tag frame
    assert np.allclose(pts_tag[0, 11], [0.0, -0.090, 0.035], atol=1e-6)
    assert np.allclose(ref_tag[0], [0.0, -0.090, 0.0], atol=1e-9)


def test_closed_loop_vive_propagation_recovers_occluded_gap():
    rng = np.random.default_rng(7)
    t_vive = np.linspace(0.0, 2.0, 201)
    t_img = np.linspace(0.05, 1.95, 58)

    head_vals = _make_pose_series(
        t_vive,
        lambda t: [0.05 * np.sin(t), 0.30 + 0.02 * np.cos(t), 0.10],
        lambda t: [0.2 * np.sin(t), 0.15 * np.cos(t), 0.1 * t],
    )
    left_vals = _make_pose_series(
        t_vive,
        lambda t: [-0.15 + 0.08 * t, -0.10 + 0.03 * np.sin(2 * t), 0.45],
        lambda t: [0.3 * np.cos(t), 0.4 * np.sin(t), 0.25 * t],
    )
    right_vals = _make_pose_series(
        t_vive,
        lambda t: [0.18 - 0.05 * t, -0.08 + 0.02 * np.cos(2 * t), 0.48],
        lambda t: [-0.25 * np.sin(t), 0.35 * np.cos(t), -0.2 * t],
    )

    head_s = ContinuousPoseStream(t_vive, head_vals)
    left_s = ContinuousPoseStream(t_vive, left_vals)
    right_s = ContinuousPoseStream(t_vive, right_vals)

    t_head_cam = np.eye(4)
    t_head_cam[:3, :3] = Rotation.from_euler("xyz", [10.0, -15.0, 5.0], degrees=True).as_matrix()
    t_head_cam[:3, 3] = [0.06, -0.02, 0.05]

    b_left = np.eye(4)
    b_left[:3, :3] = Rotation.from_euler("xyz", [2.0, -3.0, 1.0], degrees=True).as_matrix()
    b_left[:3, 3] = [0.015, 0.032, 0.004]

    b_right = np.eye(4)
    b_right[:3, :3] = Rotation.from_euler("xyz", [-1.0, 2.0, -2.0], degrees=True).as_matrix()
    b_right[:3, 3] = [-0.005, 0.028, 0.006]

    h_img = head_s.sample(t_img)
    sl_img = left_s.sample(t_img)
    sr_img = right_s.sample(t_img)
    gt_left = np.linalg.inv(h_img @ t_head_cam) @ sl_img @ b_left
    gt_right = np.linalg.inv(h_img @ t_head_cam) @ sr_img @ b_right

    # Observe tags outside a 20-frame middle occlusion window [20..39]
    obs = {0: {}, 5: {}}
    for i in range(len(t_img)):
        if 20 <= i < 40:
            continue
        obs[0][i] = gt_left[i]
        if i % 2 == 0:
            obs[5][i] = gt_right[i]

    fitted_t, fitted_status, metrics = fit_episode_trajectories(t_img, head_s, left_s, right_s, obs)

    assert metrics["sides"]["left"]["rejected_outliers"] == 0
    assert metrics["sides"]["right"]["rejected_outliers"] == 0
    assert np.all(fitted_status[0][20:40] == "VIVE_PROPAGATED")
    assert np.all(fitted_status[5][20:40] == "VIVE_PROPAGATED")

    err_pos_mm = np.linalg.norm(fitted_t[0][20:40, :3, 3] - gt_left[20:40, :3, 3], axis=1) * 1000.0
    err_rot_deg = angle(gt_left[20:40, :3, :3], fitted_t[0][20:40, :3, :3])
    assert np.max(err_pos_mm) < 1.0
    assert np.max(err_rot_deg) < 0.2
    assert rng is not None


def test_cli_help_includes_fit_hands(capsys):
    try:
        main(["fit-hands", "--help"])
    except SystemExit as exc:
        assert exc.code == 0
    out = capsys.readouterr().out
    assert "--dy-mm" in out
    assert "--d-mcp-mm" in out
    assert "--norm-mid-mm" not in out


def test_rectified_projection_matches_pinhole_and_unprojects():
    import cv2

    k = np.array([[811.2, 0, 937.3], [0, 811.2, 600.6], [0, 0, 1]])
    intrinsics = [0.0, 0.0, k[0, 0], k[1, 1], k[0, 2], k[1, 2]]
    points = np.array([[-0.3, -0.2, 0.5], [0.0, 0.0, 1.0], [0.4, 0.25, 0.6]])
    pixels, valid = project_ds(points, intrinsics)
    expected, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), k, None)
    assert np.all(valid)
    assert np.allclose(pixels, expected.reshape(-1, 2), atol=1e-9)
    rays = rays_ds(pixels, intrinsics)
    assert np.allclose(rays, points / np.linalg.norm(points, axis=1, keepdims=True))
    _, behind = project_ds(np.array([[0.1, 0.2, -0.5]]), intrinsics)
    assert not behind[0]


def test_left_rectified_default_and_fisheye_override():
    from vive_tag_tracker.cli import build_parser

    parser = build_parser()
    for command in ("fit-hands", "fit-hands-batch"):
        args = [command, "session", "--out", "output"]
        assert parser.parse_args(args).camera_stream == "rectified"
        assert parser.parse_args([*args, "--camera-stream", "fisheye"]).camera_stream == "fisheye"


def test_python_hand_fitting_defaults_to_rectified_left():
    from inspect import signature

    from vive_tag_tracker.hand_overlay import fit_and_overlay, fit_batch

    for fit in (fit_and_overlay, fit_batch):
        assert signature(fit).parameters["camera_stream"].default == "rectified"
