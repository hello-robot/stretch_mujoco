from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from stretch_mujoco.datamodels.status_stretch_joints import StatusStretchJoints
from stretch_mujoco.stretch_mujoco_simulator import StretchMujocoSimulator


@pytest.mark.parametrize(
    "joint, goal, actual, expected",
    [
        ("head_tilt", -0.5, -0.0213, "-27.4deg"),
        ("wrist_yaw", 0.5, 0.0, "28.6deg"),
        ("lift", 0.6, 0.475, "12.5cm"),
        ("arm", 0.1, 0.15, "-5.0cm"),
        ("gripper", 0.2, 0.1, "0.1"),
    ],
)
def test_timeout_uses_joint_units(capsys, joint, goal, actual, expected):
    status = StatusStretchJoints.default()
    getattr(status, joint).pos = actual
    sim = Mock()
    sim.data_proxies.get_command.return_value.move_to = {joint: SimpleNamespace(pos=goal)}
    sim.pull_status.return_value = status

    result = StretchMujocoSimulator.wait_until_at_setpoint(sim, joint, timeout=0)

    assert result is False
    assert capsys.readouterr().out.strip().endswith(f"Diff: {expected}")
