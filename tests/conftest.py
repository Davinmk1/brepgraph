import build123d as bd
import numpy as np
import pytest
from scipy.spatial.transform import Rotation


@pytest.fixture(scope="session")
def pose():
    """A fixed generic rigid motion as ``(rotation matrix, translation, Location)``."""
    matrix = Rotation.from_euler("xyz", [31.0, -47.0, 112.0], degrees=True).as_matrix()
    translation = np.array([12.5, -80.0, 33.0])
    plane = bd.Plane(origin=tuple(translation), x_dir=tuple(matrix[:, 0]), z_dir=tuple(matrix[:, 2]))
    return matrix, translation, bd.Location(plane)
