import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vive_tag_tracker.data.repair import apply
from vive_tag_tracker.tracking.delta import _bridge_freezes, _repair
from vive_tag_tracker.tracking.mount import solve_hands
from vive_tag_tracker.tracking.trajectory import ContinuousPoseStream


def test_delta_preserves_motion_across_occlusion_with_independent_origins(camera_mount):
    t = np.arange(41) / 30
    raw = np.zeros((len(t), 6))
    raw[:, 0] = 0.1 * np.sin(5 * t)
    raw[:, 2] = 0.5
    truth = ContinuousPoseStream(t, raw)
    head = ContinuousPoseStream(t, np.zeros_like(raw))
    streams = [head]
    obs = {}
    for tid, bias in [(0, 6.0), (5, -2.0)]:
        shifted = raw.copy()
        shifted[:, 0] += bias
        streams.append(ContinuousPoseStream(t, shifted))
        mount = np.eye(4)
        mount[1, 3] = 0.0315
        tags = np.linalg.inv(camera_mount) @ truth.m @ mount
        obs[tid] = {i: tags[i] for i in range(len(t)) if i < 10 or i >= 30}
    sol, fit, status, metrics = solve_hands(t, streams, obs)
    for side, tid, stream in zip(("left", "right"), (0, 5), streams[1:], strict=True):
        values = raw.copy()
        values[:, :3] = stream.m[:, :3, 3]
        np.testing.assert_allclose(apply(sol[side], t, values), raw, atol=1e-7)
        np.testing.assert_allclose(fit[tid], tags, atol=1e-7)
        assert np.all(status[tid][10:30] == "VIVE_PROPAGATED")
        np.testing.assert_allclose(
            metrics["sides"][side]["attitude_alignment"], np.eye(3), atol=1e-7
        )


def test_offset_interpolation_holds_edges_and_rejects_outlier():
    t = np.arange(7, dtype=float)
    raw = np.zeros((7, 6))
    raw[:, 0] = 6 + t**2
    stream = ContinuousPoseStream(t, raw)
    visual = stream.m[[1, 3, 5], :3, 3].copy()
    visual[:, 0] += [-6, 2, -5.92]
    alignment = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    fixed = stream.m.copy()
    keep = _repair(t, fixed, t[[1, 3, 5]], visual, alignment)
    np.testing.assert_array_equal(keep, [True, False, True])
    np.testing.assert_allclose(
        fixed[:, :3, 3],
        raw[:, :3] + np.column_stack([np.interp(t, [1, 5], [-6, -5.92]), np.zeros((7, 2))]),
    )
    np.testing.assert_allclose(fixed[0, :3, :3], alignment)


def test_freeze_bridges_position_and_rotation_only_with_recovery():
    t = np.arange(40) / 100
    raw = np.zeros((40, 6))
    raw[15:, 0] = 0.2
    raw[15:, 5] = 90
    stream = ContinuousPoseStream(t, raw)
    fixed, spans = _bridge_freezes(t, stream.m)
    assert spans == [[0.0, 0.19]]
    np.testing.assert_allclose(fixed[:20, 0, 3], np.linspace(0, 0.2, 20))
    np.testing.assert_allclose(
        Rotation.from_matrix(fixed[:20, :3, :3]).magnitude(), np.linspace(0, np.pi / 2, 20)
    )
    np.testing.assert_array_equal(fixed[20:], stream.m[20:])


def test_missing_hand_is_unanchored(camera_mount):
    t = np.arange(10.0)
    stream = ContinuousPoseStream(t, np.zeros((10, 6)))
    with pytest.raises(ValueError, match="right: UNANCHORED"):
        solve_hands(t, [stream] * 3, {0: dict(enumerate(stream.m)), 5: {}})


def test_review_handles_unprojectable_raw_wrist(tmp_path, monkeypatch, camera_mount):
    import json

    from vive_tag_tracker.reporting import quality

    ts = np.arange(12) / 30
    raw = np.zeros((len(ts), 6))
    raw[:, 2] = -2
    wrist = ContinuousPoseStream(ts, raw)
    head = ContinuousPoseStream(ts, np.zeros_like(raw))
    tag = np.eye(4)
    tag[2, 3] = 0.5
    obs = {tid: dict.fromkeys(range(len(ts)), tag) for tid in (0, 5)}
    streams = [head, wrist, wrist]
    sol, fit, status, metrics = solve_hands(ts, streams, obs)
    quads = {i: [(tid, np.zeros((4, 2))) for tid in obs] for i in range(len(ts))}
    monkeypatch.setattr(quality, "camera", lambda root: (None, [0, 0, 600, 600, 320, 240]))
    (tmp_path / "diagnostics").mkdir()
    quality.assess(tmp_path, tmp_path, ts, streams, sol, fit, status, metrics, obs, quads)
    json.dumps(metrics, allow_nan=False)
    for side in metrics["sides"].values():
        assert side["before"]["px"] is None
        assert np.isfinite(side["after"]["px"])
