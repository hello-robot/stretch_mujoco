from unittest.mock import Mock

import pytest

from stretch_mujoco.datamodels.status_stretch_joints import StatusStretchJoints
from stretch_mujoco.enums.actuators import Actuators
from stretch_mujoco.stretch_mujoco_simulator import StretchMujocoSimulator


@pytest.mark.parametrize("wheel", [Actuators.left_wheel_vel, "right_wheel_vel"])
def test_wait_tracks_the_requested_wheel(wheel):
    sim = Mock(spec=StretchMujocoSimulator)
    sim.is_running.return_value = True
    samples = []
    for i, position in enumerate([0, 1, 1, 1, 2, 2]):
        status = StatusStretchJoints.default()
        status.base.left_wheel_pos = position if wheel == Actuators.left_wheel_vel else i
        status.base.right_wheel_pos = i if wheel == Actuators.left_wheel_vel else position
        samples.append(status)
    sim.pull_status.side_effect = samples

    # Each wait needs its own baseline, even if the first sample matches the last stop.
    for expected_calls in (3, 6):
        assert StretchMujocoSimulator.wait_while_is_moving(sim, wheel, check_interval=0)
        assert sim.pull_status.call_count == expected_calls
