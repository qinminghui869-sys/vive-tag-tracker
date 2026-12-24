import numpy as np
import pytest

from vive_tag_tracker.data.repair import apply, match
from vive_tag_tracker.hands.world_points import world_points
from vive_tag_tracker.pipeline.repair import process
from vive_tag_tracker.reporting.quality import flags
from vive_tag_tracker.tracking.trajectory import ContinuousPoseStream


def test_identical_poses_choose_closest_native_time():
    v = np.zeros((3, 6))
    raw = v.copy()
    raw[-1, 0] = 1
    np.testing.assert_array_equal(match(np.arange(3), v, [1.98, 0.2, 1], raw), [2, 0, -1])


def test_world_correction_is_left_multiplied_and_held_at_edges():
    m = np.repeat(np.eye(4)[None], 2, axis=0)
    m[1, 0, 3] = 2
    raw = np.zeros((4, 6))
    raw[-1, 0] = np.nan
    out = apply((np.array([0, 1]), m, None), np.array([-1, 0.5, 2, 3]), raw)
    np.testing.assert_allclose(out[:, 0], [0, 1, 2, np.nan])


def test_world_points_interpolation_and_gap():
    q = np.array([0, 0.01, 0.1, 0.2, 0.3])
    local = np.ones((5, 1, 3)) * [1, 2, 3]
    pts, ok = world_points(q, local, np.array([0, 0.02, 0.2]), np.zeros((3, 3)), np.zeros((3, 3)))
    np.testing.assert_array_equal(ok, [True, True, False, True, False])
    np.testing.assert_allclose(pts[0, 0], [1, 2, 3])
    assert np.isnan(pts[~ok]).all()


def test_freeze_gap_and_range_are_distinct():
    s = ContinuousPoseStream(np.r_[np.arange(15) / 100, 0.4], np.zeros((16, 6)))
    outside, gap, frozen = flags(s, np.array([-0.1, 0.03, 0.2]))
    assert outside[0] and frozen[1] and not gap[1] and gap[2]


def test_source_cannot_be_overwritten(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        process(tmp_path, tmp_path, True)


@pytest.mark.parametrize("side", ["left", "right"])
def test_tag_landmarks_equal_fitted_25_at_skeleton_timestamp(side):
    from scipy.spatial.transform import Rotation

    from vive_tag_tracker.hands.rigid import transform_hand_to_tag
    from vive_tag_tracker.hands.world_points import NODES, tag_local

    skeleton = np.random.default_rng(5).normal(size=(2, 25, 3)) * 0.04
    b = np.eye(4)
    b[:3, :3] = Rotation.from_euler("xyz", [0.1, 0.2, 0.4]).as_matrix()
    b[:3, 3] = [0.04, 0.03, -0.01]
    tag, _ = transform_hand_to_tag(skeleton, side == "left")
    local = tag_local(skeleton, side, b)
    t = np.array([0.0, 0.01])
    xyz = np.array([[0.0, 0.0, 0.0], [0.2, 0.3, 0.5]])
    angles = np.array([[0.0, 0.0, 0.0], [20.0, -30.0, 60.0]])
    pts, valid = world_points(t - 0.01, local, t, xyz, angles)
    assert valid.tolist() == [False, True]
    assert np.isnan(pts[0]).all()
    np.testing.assert_allclose(pts[1], tag[1, NODES] @ b[:3, :3].T + b[:3, 3], atol=1e-10)


def test_repair_export_only_writes_only_six_tables_and_meta(tmp_path, monkeypatch, camera_mount):
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    from vive_tag_tracker.data.repair import POSE
    from vive_tag_tracker.tracking.cache import EP, RGB

    session = tmp_path / "session_a"
    ep = session / EP
    ep.mkdir(parents=True)
    (session / "meta").mkdir()
    (session / "meta/info.json").write_text(
        json.dumps({"features": {"observation.hand_skeleton": {"fps": 30}}})
    )
    (session / "meta/episodes_stats.jsonl").write_text(
        json.dumps({"episode_index": 0, "stats": {}}) + "\n"
    )

    n = 15
    ts = np.arange(n, dtype=float) / 30.0
    base = dict(timestamp=ts, episode_index=np.zeros(n, dtype=np.int64))
    pq.write_table(pa.table(base), ep / f"{RGB}.parquet")
    for key in ("head", "left_wrist", "right_wrist"):
        cols = {c: np.zeros(n) for c in POSE}
        if key != "head":
            cols["x"] = (
                np.linspace(0.1, 0.2, n) if key == "left_wrist" else np.linspace(-0.2, -0.1, n)
            )
            cols["z"] = np.full(n, 0.5)
        pq.write_table(pa.table({**base, **cols}), ep / f"observation.{key}_pose.parquet")
    wrist_cols = {}
    for side in ("left", "right"):
        for c in POSE:
            val = np.zeros(n)
            if c == "x":
                val = np.linspace(0.1, 0.2, n) if side == "left" else np.linspace(-0.2, -0.1, n)
            elif c == "z":
                val = np.full(n, 0.5)
            wrist_cols[f"{side}_wrist_{c}"] = val
    for name in ("action", "observation.state"):
        pq.write_table(pa.table({**base, **wrist_cols}), ep / f"{name}.parquet")

    rng = np.random.default_rng(7)
    skel = {f"node{i:02d}_{a}": rng.normal(0.0, 0.03, size=n) for i in range(50) for a in "xyz"}
    for h in (0, 25):
        skel[f"node{h + 11:02d}_z"] += 0.08
        skel[f"node{h + 20:02d}_x"] += 0.04
    pq.write_table(pa.table({**base, **skel}), ep / "observation.hand_skeleton.parquet")

    flip = False

    def fake_obs(_root, path=None):
        assert path is None
        obs = {0: {}, 5: {}}
        for i in range(n):
            for tid, sx in ((0, 0.1 + 0.1 * i / (n - 1)), (5, -0.2 + 0.1 * i / (n - 1))):
                t_cam_tag = np.eye(4)
                t_cam_tag[:3, 3] = [sx, 0.0, 0.5]
                obs[tid][i] = t_cam_tag @ np.diag([-1, 1, -1, 1]) if flip else t_cam_tag
        return obs, {}

    monkeypatch.setattr("vive_tag_tracker.pipeline.repair.observations", fake_obs)

    out = tmp_path / "exported"
    result = process(session, out)
    assert result["T_head_rectified_camera"] == camera_mount.tolist()
    assert result["export_only"] is True
    assert max(result["checks"]["max_coordinate_error_m"].values()) < 2e-6
    assert len(list((out / EP).glob("*.parquet"))) == 6
    assert (out / "meta/info.json").is_file()
    assert (out / "meta/episodes_stats.jsonl").is_file()
    assert not (out / "diagnostics").exists()
    assert not (out / "videos").exists()
    assert not (out / "report.md").exists()

    with pytest.raises(FileExistsError):
        process(session, out)
    marker = out / "diagnostics/metrics.json"
    marker.parent.mkdir()
    marker.write_text("{}")
    assert process(session, out, overwrite=True)["export_only"] is True
    assert not marker.exists()

    # Equivalent physical observations must yield identical normalized exports.
    flip = True
    (session / "meta/episodes_stats.jsonl").unlink()
    forced = tmp_path / "forced"
    m = process(session, forced, force_flip_y=True)
    assert m["point_mapping"] == "single_forced_y180_v1"
    stats = json.loads((forced / "meta/episodes_stats.jsonl").read_text())["stats"]
    assert set(stats) == {f.stem for f in (forced / EP).glob("*.parquet")}
    for side in ("left", "right"):
        spec = m["sides"][side]
        np.testing.assert_allclose(
            spec["B_wrist_tag"], np.array(spec["B_physical"]) @ np.diag([-1, 1, -1, 1])
        )
    for path in (out / EP).glob("*.parquet"):
        same = pq.read_table(path).equals(pq.read_table(forced / EP / path.name))
        assert same


def test_repair_camera_uses_rectified_video_and_pinhole_intrinsics(tmp_path):
    import cv2
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    from vive_tag_tracker.tracking.cache import EP, RGB, camera, timestamps

    assert RGB == "observation.images.headband_left_rgb_rectified"
    session = tmp_path / "session_rect"
    ep = session / EP
    ep.mkdir(parents=True)
    (session / "calibrations").mkdir()
    (session / "calibrations/rectify_params.yaml").write_text(
        yaml.safe_dump(
            {
                "cameras": {
                    "headband_left_rgb_rectified": {
                        "intrinsics": [320.0, 321.0, 160.0, 120.0],
                        "resolution": [320, 240],
                    }
                }
            }
        )
    )
    video_dir = session / "videos/chunk-000" / RGB
    video_dir.mkdir(parents=True)
    video_file = video_dir / "episode_000000.mp4"
    writer = cv2.VideoWriter(str(video_file), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    for _ in range(4):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    ts = np.arange(4, dtype=float) / 30.0
    pq.write_table(
        pa.table({"timestamp": ts, "episode_index": np.zeros(4, dtype=np.int64)}),
        ep / f"{RGB}.parquet",
    )

    found_video, intrinsics = camera(session)
    assert found_video == video_file.resolve()
    assert intrinsics == [0.0, 0.0, 320.0, 321.0, 160.0, 120.0]
    np.testing.assert_allclose(timestamps(session), ts)
