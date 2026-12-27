import math

import pytest

from stretch_mujoco.enums.stretch_cameras import CameraSettings, StretchCameras


@pytest.mark.parametrize("width, height", [(1280, 720), (720, 1280), (800, 800)])
def test_vertical_fov_uses_the_same_focal_length(width, height):
    horizontal = 70
    focal_pixels = (width / 2) / math.tan(math.radians(horizontal / 2))
    expected = math.degrees(2 * math.atan2(height / 2, focal_pixels))
    actual = CameraSettings.field_of_view_vertical_from_horizontal(horizontal, width, height)
    assert actual == int(expected)


def test_navigation_sensor_fov_is_narrower_vertically():
    settings = StretchCameras.cam_nav_rgb.initial_camera_settings
    assert settings.sensor_resolution == (1280, 720)
    assert settings.field_of_view_vertical_in_degrees == 42
