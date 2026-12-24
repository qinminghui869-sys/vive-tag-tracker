import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vive_tag_tracker.tracking import mount
from vive_tag_tracker.tracking.trajectory import ContinuousPoseStream


@pytest.mark.parametrize("flipped", [False, True])
def test_physical_mount_and_per_session_alignment(flipped, camera_mount):

    ts = np.arange(15) * 0.03
    head = ContinuousPoseStream(ts, np.zeros((len(ts), 6)))
    raw = np.zeros((len(ts), 6))
    raw[:, 3] = np.arange(len(ts)) * 3
    wrist = ContinuousPoseStream(ts, raw)
    truth = wrist.m.copy()
    truth[:, :3, :3] = Rotation.from_euler("z", 0.4).as_matrix() @ truth[:, :3, :3]
    truth[:, :3, 3] = [0.1, 0.2, 0.3]
    b = np.eye(4)
    b[1, 3] = 0.0315
    tags = np.linalg.inv(camera_mount) @ truth @ b
    physical = tags @ mount.FLIP if flipped else tags
    obs = {tid: {3: physical[3]} for tid in (0, 5)}
    sol, fit, _, metrics = mount.solve_hands(ts, [head, wrist, wrist], obs, force_flip_y=flipped)
    for side, tid in (("left", 0), ("right", 5)):
        assert metrics["sides"][side]["sparse_anchors"]
        np.testing.assert_allclose(sol[side][1] @ wrist.m, truth, atol=1e-9)
        np.testing.assert_allclose(sol[side][2], b)
        np.testing.assert_allclose(fit[tid], tags, atol=1e-9)
