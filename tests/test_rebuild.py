import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tests.helpers import T
from vive_tag_tracker.config import template
from vive_tag_tracker.geometry import CorrectedTrajectory, SourceTrajectory
from vive_tag_tracker.rebuild import correct_table, verify_table


def models(B, A):
    s = SourceTrajectory([0.0, 0.01], [T(0), T(0.01)], template()["thresholds"])
    m = CorrectedTrajectory(s, B, [{"timestamp": 0, "segment": 0, "A_world": A}])
    return {"left": m, "right": m}


def test_reference_origin_does_not_shift_world_hand():
    m = models(T(0.1, 40), np.eye(4))
    table = pa.table(
        {
            "timestamp": [0.0, 0.01],
            "episode_index": [0, 0],
            "wrist_x": [0.5, 0.51],
            "wrist_y": [0.2, 0.2],
            "wrist_z": [0.1, 0.1],
            "unrelated": ["a", "b"],
        }
    )
    result, changed, q = correct_table(table, "observation.hand_left_points", m, template())
    for c in ["wrist_x", "wrist_y", "wrist_z"]:
        assert result[c].equals(table[c])
    assert result["unrelated"].equals(table["unrelated"])


def test_world_rigid_transform_keeps_joint_distance_and_missing():
    m = models(T(0.1), T(0.3, 60))
    t = pa.table(
        {
            "timestamp": [0.0, 0.01],
            "wrist_x": [0.5, np.nan],
            "wrist_y": [0.2, 0.2],
            "wrist_z": [0.1, None],
            "tip_x": [0.6, 0.6],
            "tip_y": [0.2, 0.2],
            "tip_z": [0.1, 0.1],
        }
    )
    o, _, _ = correct_table(t, "observation.hand_left_points", m, template())
    a = np.array([o["wrist_" + c][0].as_py() for c in "xyz"])
    b = np.array([o["tip_" + c][0].as_py() for c in "xyz"])
    np.testing.assert_allclose(np.linalg.norm(a - b), 0.1)
    assert o["wrist_z"][1].as_py() is None
    assert np.isnan(o["wrist_x"][1].as_py())


def test_wrist_state_same_trajectory_and_roundtrip(tmp_path):
    cfg = template()
    m = models(T(0.1, 20), T(0.3, 40))
    t = pa.table(
        {
            "timestamp": [0.0, 0.005, 0.01],
            "episode_index": [0, 0, 0],
            **{c: np.zeros(3, dtype=np.float32) for c in ["x", "y", "z", "roll", "pitch", "yaw"]},
        }
    ).replace_schema_metadata({b"test": b"keep"})
    o, changed, _ = correct_table(t, "observation.left_wrist_pose", m, cfg)
    state = pa.table(
        {
            "timestamp": [0.0, 0.005, 0.01],
            **{
                s + "_wrist_" + c: np.zeros(3, dtype=np.float32)
                for s in ["left", "right"]
                for c in ["x", "y", "z", "roll", "pitch", "yaw"]
            },
        }
    )
    so, _, _ = correct_table(state, "action", m, cfg)
    for c in ["x", "y", "z", "roll", "pitch", "yaw"]:
        np.testing.assert_allclose(o[c].to_numpy(), so["left_wrist_" + c].to_numpy())
    p = tmp_path / "roundtrip.parquet"
    pq.write_table(o, p)
    verify_table(t, pq.read_table(p), o, changed)


def test_diagnostic_is_exact_passthrough():
    t = pa.table(
        {
            "timestamp": [0.0],
            "x": [1.0],
            "y": [2.0],
            "z": [3.0],
            "roll": [0.0],
            "pitch": [0.0],
            "yaw": [0.0],
        }
    )
    out, changed, _ = correct_table(
        t, "observation.left_wrist_pose", models(T(2), T(3)), template(), diagnostic=True
    )
    assert out.equals(t) and not changed
