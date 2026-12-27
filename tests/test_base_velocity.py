import pytest

from stretch_mujoco.datamodels.status_stretch_joints import StatusStretchJoints
from stretch_mujoco.enums.actuators import Actuators
from stretch_mujoco.utils import diff_drive_fwd_kinematics


@pytest.mark.parametrize("actuator", [Actuators.base_translate, Actuators.base_rotate])
@pytest.mark.parametrize("wheels", [(0, 0), (1, 1), (-1, 1), (2, -3)])
def test_relative_velocity_uses_differential_drive_components(actuator, wheels):
    status = StatusStretchJoints.default()
    status.base.x, status.base.y, status.base.theta = 0.5, 1.0, 1.5
    forward, yaw_rate = diff_drive_fwd_kinematics(*wheels)
    status.base.x_vel = forward
    status.base.theta_vel = yaw_rate

    assert actuator.get_velocity_relative(status) == (forward, 0.0, yaw_rate)
    assert actuator.get_position_relative(status) == (0.5, 1.0, 1.5)
