import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vive_tag_tracker.tracking import mount
from vive_tag_tracker.tracking.trajectory import ContinuousPoseStream


@pytest.mark.parametrize(("deg", "expected"), [(1, 0), (178, 180), (90, None)])
def test_direction_does_not_guess_ambiguous_mount(deg, expected):
    assert mount.direction(Rotation.from_euler("y", deg, degrees=True).as_matrix())[0] == expected


def test_compensation_uses_local_y_and_preserves_wrist(monkeypatch):
    ts = np.arange(15) * 0.03
    stream = ContinuousPoseStream(ts, np.zeros((len(ts), 6)))
    obs = {tid: {j: np.eye(4) for j in range(len(ts))} for tid in (0, 5)}

    def fake_fit(*args, solution):
        stack = np.repeat(np.eye(4)[None], len(ts), axis=0)
        b = mount.FLIP.copy()
        b[0, 3] = 0.02
        solution.update(
            time=ts, dt=0.0, world_camera=stack, left=(ts, stack, b), right=(ts, stack, np.eye(4))
        )
        return {0: stack @ b, 5: stack}, {}, dict(sides=dict(left={}, right={}))

    monkeypatch.setattr(mount, "fit_delta", fake_fit)
    sol, fit, _, metrics = mount.solve_hands(ts, [stream] * 3, obs)
    assert metrics["sides"]["left"]["mount_y_deg"] == 180
    assert metrics["sides"]["right"]["mount_y_deg"] == 0

    np.testing.assert_allclose(fit[0][0], sol["left"][2])
    np.testing.assert_allclose(fit[0][0, :3, 3], [0.02, 0, 0])
    np.testing.assert_allclose(fit[0][0, :3, :3], np.eye(3))
