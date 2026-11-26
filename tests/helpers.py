import numpy as np
from scipy.spatial.transform import Rotation


def T(x=0, angle=0):
    matrix = np.eye(4)
    matrix[0, 3] = x
    matrix[:3, :3] = Rotation.from_euler("z", angle, degrees=True).as_matrix()
    return matrix
