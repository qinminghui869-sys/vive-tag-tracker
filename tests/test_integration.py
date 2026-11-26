import json

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from scipy.spatial.transform import Rotation

from tests.helpers import T
from vive_tag_tracker.config import digest, measured_corners, save_json, signature, template
from vive_tag_tracker.correction import correct
from vive_tag_tracker.dataset import TARGETS, binding
from vive_tag_tracker.detection import detect
from vive_tag_tracker.labels import generate
from vive_tag_tracker.rebuild import rebuild


def fixture(tmp_path):
    root = tmp_path / "source"
    e = root / "data/chunk-000/episode_000000"
    e.mkdir(parents=True)
    cfg = template()
    cfg["pose"]["verified"] = True
    cfg["camera"]["verified"] = True
    cfg["camera"]["T_head_camera"] = np.eye(4).tolist()
    cfg["installation_id"] = "synthetic_fixture_not_real_measurement"
    for side in ["left", "right"]:
        cfg["devices"][side]["B_source_device"] = T(0.02, 10).tolist()
        cfg["devices"][side]["calibration_verified"] = True
    for tag in cfg["tags"]:
        if tag["id"] in [0, 5]:
            tag.update(
                enabled=True,
                black_size_m=0.028,
                measured=True,
                fit_verified=True,
                corners_device_m=measured_corners(0.028, [0, 0, 0], [1, 0, 0], [0, 1, 0]),
            )
    ts = np.arange(30) / 30
    values = {c: np.zeros(30, dtype=np.float32) for c in ["x", "y", "z", "roll", "pitch", "yaw"]}
    values["x"] = ts.astype(np.float32) * 0.1
    values["z"] = np.ones(30, dtype=np.float32) * 0.5
    pose = pa.table({"timestamp": ts, "episode_index": [0] * 30, **values}).replace_schema_metadata(
        {b"units": b"metre"}
    )
    for side in ["left", "right", "head"]:
        pq.write_table(
            pose,
            e / f"observation.{side}_pose.parquet"
            if side == "head"
            else e / f"observation.{side}_wrist_pose.parquet",
        )
    for key in ["action", "observation.state"]:
        pq.write_table(
            pa.table(
                {
                    "timestamp": ts,
                    "episode_index": [0] * 30,
                    **{s + "_wrist_" + k: v for s in ["left", "right"] for k, v in values.items()},
                    "finger": [5.0] * 30,
                }
            ),
            e / (key + ".parquet"),
        )
    for side in ["left", "right"]:
        pq.write_table(
            pa.table(
                {
                    "timestamp": ts,
                    "episode_index": [0] * 30,
                    "wrist_x": values["x"],
                    "wrist_y": np.zeros(30),
                    "wrist_z": np.full(30, 0.5),
                }
            ),
            e / f"observation.hand_{side}_points.parquet",
        )
    key = "observation.images.headband_left_rgb_rectified"
    pq.write_table(pa.table({"timestamp": ts, "episode_index": [0] * 30}), e / (key + ".parquet"))
    video = root / "videos/chunk-000" / key / "episode_000000.mp4"
    video.parent.mkdir(parents=True)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    assert writer.isOpened()
    for _ in ts:
        writer.write(np.full((480, 640, 3), 255, np.uint8))
    writer.release()
    cal = root / "calibrations"
    cal.mkdir()
    (cal / "rectify_params.yaml").write_text(
        yaml.safe_dump(
            {
                "cameras": {
                    "headband_left_rgb_rectified": {
                        "intrinsics": [500, 500, 320, 240],
                        "resolution": [640, 480],
                    }
                }
            }
        )
    )
    meta = root / "meta"
    meta.mkdir()
    save_json(meta / "readme.json", {"size_bytes": 0, "file_count": 0, "frame_count": 30})
    stats = {}
    from vive_tag_tracker.rebuild import statistics

    for key in TARGETS:
        tab = pq.read_table(e / (key + ".parquet"))
        cols = [c for c in tab.column_names if c not in ["timestamp", "episode_index"]]
        stats[key] = statistics(tab, cols)
    (meta / "episodes_stats.jsonl").write_text(
        json.dumps({"episode_index": 0, "stats": stats}) + "\n"
    )
    (root / "untouched.bin").write_bytes(b"unchanged camera/other data")
    return root, e, cfg, ts


def observations(e, cfg, ts):
    from vive_tag_tracker.dataset import stream

    rows = []
    for side in ["left", "right"]:
        source = stream(e, side, cfg)
        B = np.array(cfg["devices"][side]["B_source_device"])
        for i, t in enumerate(ts):
            S = source.sample([t])[0][0]
            V = T(0.2, 25) @ S @ B
            rows.append(
                {"side": side, "timestamp": float(t), "frame_index": i, "V_world": V.tolist()}
            )
    return {
        "schema_version": 1,
        "diagnostic": False,
        "config_sha256": signature(cfg),
        "input": binding(e),
        "observations": rows,
        "frames": [],
    }


def test_full_reconstruction_repeat_and_metadata(tmp_path):
    root, e, cfg, ts = fixture(tmp_path)
    obs = observations(e, cfg, ts)
    result = correct(e, cfg, obs, tmp_path / "correction")
    assert result["complete"]
    doc = json.loads((tmp_path / "correction/correction.json").read_text())
    before = {str(p.relative_to(root)): digest(p) for p in root.rglob("*") if p.is_file()}
    for dest in [tmp_path / "rebuilt1", tmp_path / "rebuilt2"]:
        r = rebuild(doc, dest)
        assert r["complete"]
        assert (dest / "untouched.bin").read_bytes() == b"unchanged camera/other data"
        rd = json.loads((dest / "meta/readme.json").read_text())
        assert rd["size_bytes"] == sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
        assert rd["file_count"] == sum(p.is_file() for p in dest.rglob("*"))
        target = dest / e.relative_to(root)
        wrist = pq.read_table(target / "observation.left_wrist_pose.parquet")
        state = pq.read_table(target / "observation.state.parquet")
        np.testing.assert_allclose(wrist["x"].to_numpy(), state["left_wrist_x"].to_numpy())
        assert state["finger"].to_pylist() == [5.0] * 30
        stat = json.loads((dest / "meta/episodes_stats.jsonl").read_text())["stats"][
            "observation.left_wrist_pose"
        ]
        assert stat["mean"][0] == pytest.approx(np.mean(wrist["x"].to_numpy()), abs=1e-6)
    assert before == {str(p.relative_to(root)): digest(p) for p in root.rglob("*") if p.is_file()}
    for key in TARGETS:
        rel = e.relative_to(root) / (key + ".parquet")
        assert digest(tmp_path / "rebuilt1" / rel) == digest(tmp_path / "rebuilt2" / rel)
    with pytest.raises(ValueError, match="exists"):
        rebuild(doc, tmp_path / "rebuilt1")


def test_failed_transaction_does_not_publish(tmp_path, monkeypatch):
    root, e, cfg, ts = fixture(tmp_path)
    correct(e, cfg, observations(e, cfg, ts), tmp_path / "correction")
    doc = json.loads((tmp_path / "correction/correction.json").read_text())
    import vive_tag_tracker.rebuild as module

    def fail(*args):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(module, "update_stats", fail)
    with pytest.raises(RuntimeError):
        rebuild(doc, tmp_path / "failed")
    assert not (tmp_path / "failed").exists()
    assert not list(tmp_path.glob(".failed.staging-*"))
    assert (root / "untouched.bin").exists()


def test_real_video_no_tag_diagnostic_path(tmp_path):
    root, e, cfg, ts = fixture(tmp_path)
    result = detect(e, cfg, tmp_path / "detected.json", diagnostic=True)
    assert result["accepted_observations"] == 0 and result["frames"] == 30
    r = correct(
        e,
        cfg,
        json.loads((tmp_path / "detected.json").read_text()),
        tmp_path / "corr",
        diagnostic=True,
    )
    assert not r["complete"]
    doc = json.loads((tmp_path / "corr/correction.json").read_text())
    rebuild(doc, tmp_path / "out")
    for k in TARGETS:
        assert digest(e / (k + ".parquet")) == digest(
            tmp_path / "out" / e.relative_to(root) / (k + ".parquet")
        )


def test_labels_print_before_installation_measurement(tmp_path):
    result = generate(template(), tmp_path / "labels")
    assert result["pages"] == 2
    manifest = json.loads((tmp_path / "labels/manifest.json").read_text())
    assert [tag["id"] for tag in manifest["tags"]] == [0, 5]


def test_stale_source_rejected(tmp_path):
    root, e, cfg, ts = fixture(tmp_path)
    obs = observations(e, cfg, ts)
    p = e / "observation.head_pose.parquet"
    t = pq.read_table(p)
    pq.write_table(t.set_column(t.schema.get_field_index("x"), "x", pa.array(np.ones(30))), p)
    with pytest.raises(ValueError, match="Stale"):
        correct(e, cfg, obs, tmp_path / "corr")


def test_rendered_top_tag_video_detection(tmp_path):
    from vive_tag_tracker.dataset import video_path
    from vive_tag_tracker.detection import project
    from vive_tag_tracker.labels import cells

    root, e, cfg, ts = fixture(tmp_path)
    head = pq.read_table(e / "observation.head_pose.parquet")
    for column in ["x", "y", "z", "roll", "pitch", "yaw"]:
        head = head.set_column(
            head.schema.get_field_index(column),
            head.schema.field(column),
            pa.array(np.zeros(30, dtype=np.float32)),
        )
    pq.write_table(head, e / "observation.head_pose.parquet")
    K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
    writer = cv2.VideoWriter(str(video_path(e)), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    for index in range(30):
        frame = np.full((480, 640), 255, np.uint8)
        for side in ["left", "right"]:
            Tcam = np.eye(4)
            Tcam[:3, :3] = Rotation.from_euler(
                "xyz", [40, -30, 10 + index * 0.2], degrees=True
            ).as_matrix()
            Tcam[:3, 3] = [-0.08 if side == "left" else 0.08, 0, 0.25]
            for tag in cfg["tags"]:
                if tag["enabled"] and tag["side"] == side:
                    quad = project(tag["corners_device_m"], Tcam, K).astype(np.float32)
                    code = np.repeat(np.repeat(cells(tag["id"]), 100, axis=0), 100, axis=1)
                    h = cv2.getPerspectiveTransform(
                        np.array([[0, 0], [799, 0], [799, 799], [0, 799]], np.float32), quad
                    )
                    warped = cv2.warpPerspective(code, h, (640, 480), borderValue=255)
                    frame = np.minimum(frame, warped)
        writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    writer.release()
    result = detect(e, cfg, tmp_path / "rendered.json")
    doc = json.loads((tmp_path / "rendered.json").read_text())
    assert result["accepted_observations"] >= 20
    assert {r["side"] for r in doc["observations"]} == {"left", "right"}
    for side in ["left", "right"]:
        good = [r for r in doc["observations"] if r["side"] == side]
        expected_x = -0.08 if side == "left" else 0.08
        assert abs(np.median([r["V_world"][0][3] for r in good]) - expected_x) < 0.005


def test_explicit_frame_mapping_and_invalid_mapping(tmp_path):
    from vive_tag_tracker.dataset import VIDEO_KEY, frame_times

    root, episode, _, times = fixture(tmp_path)
    pq.write_table(pa.table({"timestamp": times[:10]}), episode / (VIDEO_KEY + ".parquet"))
    pq.write_table(
        pa.table({"timestamp": np.arange(60) / 60}),
        episode / "observation.images.headband_left_rgb.parquet",
    )
    with pytest.raises(ValueError, match="no frame mapping"):
        frame_times(episode, 30)
    mapping = root / "calibrations/frame_mapping.parquet"
    pq.write_table(
        pa.table({"frame_index": np.arange(30), "left_source_index": np.arange(30) * 2}), mapping
    )
    mapped, mode = frame_times(episode, 30)
    np.testing.assert_allclose(mapped, times)
    assert mode == "explicit_left_source_index"
    pq.write_table(
        pa.table({"frame_index": np.arange(30), "left_source_index": np.full(30, 100)}), mapping
    )
    with pytest.raises(ValueError, match="outside"):
        frame_times(episode, 30)


def test_preview_exports_video_csv_and_rrd(tmp_path):
    from vive_tag_tracker.preview import preview

    pytest.importorskip("rerun")
    _, episode, config, times = fixture(tmp_path)
    correct(episode, config, observations(episode, config, times), tmp_path / "correction")
    doc = json.loads((tmp_path / "correction/correction.json").read_text())
    result = preview(doc, tmp_path / "preview", max_frames=3)
    assert result["frames"] == 3 and result["rrd"]
    for name in [
        "overlay.mp4",
        "comparison.rrd",
        "trajectory_comparison.csv",
        "preview_manifest.json",
    ]:
        assert (tmp_path / "preview" / name).stat().st_size > 0
    cap = cv2.VideoCapture(str(tmp_path / "preview/overlay.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    cap.release()


def test_calibration_command_writes_verified_mounts(tmp_path):
    from vive_tag_tracker.calibration import calibrate
    from vive_tag_tracker.config import validate
    from vive_tag_tracker.dataset import stream

    _, episode, config, times = fixture(tmp_path)
    phase = np.arange(len(times)) * 0.3
    angles = np.column_stack([30 * np.sin(phase), 25 * np.cos(phase), phase * 5])
    mounts = {
        side: np.asarray(config["devices"][side]["B_source_device"]) for side in ["left", "right"]
    }
    rows = []
    for side in mounts:
        path = episode / f"observation.{side}_wrist_pose.parquet"
        table = pq.read_table(path)
        for i, name in enumerate(["roll", "pitch", "yaw"]):
            field = table.schema.field(name)
            table = table.set_column(
                table.schema.get_field_index(name), field, pa.array(angles[:, i], type=field.type)
            )
        pq.write_table(table, path)
        matrices = stream(episode, side, config).sample(times)[0]
        rows.extend(
            {
                "side": side,
                "timestamp": float(t),
                "frame_index": i,
                "V_world": (matrix @ mounts[side]).tolist(),
            }
            for i, (t, matrix) in enumerate(zip(times, matrices))
        )
        config["devices"][side]["B_source_device"] = None
        config["devices"][side]["calibration_verified"] = False
    observed = {
        "diagnostic": False,
        "config_sha256": signature(config),
        "input": binding(episode),
        "observations": rows,
    }
    output = tmp_path / "calibrated.json"
    calibrate(episode, config, observed, output)
    calibrated = json.loads(output.read_text())
    validate(calibrated, measured=True, calibrated=True)
    for side, mount in mounts.items():
        np.testing.assert_allclose(
            calibrated["devices"][side]["B_source_device"], mount, atol=1e-10
        )
