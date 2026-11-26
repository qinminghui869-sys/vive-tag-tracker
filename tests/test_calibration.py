import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tests.helpers import T
from vive_tag_tracker.calibration import fit_installation


def test_known_mount_recovered_and_heldout():
    S = np.tile(np.eye(4), (32, 1, 1))
    t = np.arange(32) * 0.3
    S[:, :3, :3] = Rotation.from_euler(
        "xyz", np.column_stack([30 * np.sin(t), 25 * np.cos(t), t * 5]), degrees=True
    ).as_matrix()
    S[:, :3, 3] = np.column_stack([t * 0.02, t * 0.01, t * 0])
    B = T(0.03, 25)
    found, report = fit_installation(S, S @ B)
    np.testing.assert_allclose(found, B, atol=1e-12)
    assert report["passed"] and report["heldout_count"] == 8


def test_static_calibration_rejected():
    S = np.tile(np.eye(4), (20, 1, 1))
    with pytest.raises(ValueError, match="motion"):
        fit_installation(S, S)
