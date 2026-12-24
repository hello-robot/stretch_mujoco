import cv2
import numpy as np
import pytest

from stretch_mujoco.utils import get_depth_color_map


@pytest.mark.parametrize("value", [0.0, 2.0, np.nan, np.inf])
def test_depth_map_without_a_range(value):
    depth = np.full((2, 3), value, dtype=np.float32)
    with np.errstate(all="raise"):
        colors = get_depth_color_map(depth)
    expected = cv2.applyColorMap(np.zeros(depth.shape, dtype=np.uint8), cv2.COLORMAP_JET)
    np.testing.assert_array_equal(colors, expected)


def test_nonfinite_depth_does_not_hide_valid_pixels():
    depth = np.array([[1.0, np.nan, 2.0], [np.inf, 3.0, -np.inf]])
    with np.errstate(all="raise"):
        colors = get_depth_color_map(depth, cv2.COLORMAP_VIRIDIS)
    indices = np.array([[255, 0, 127], [0, 0, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(colors, cv2.applyColorMap(indices, cv2.COLORMAP_VIRIDIS))
