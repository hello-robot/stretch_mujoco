from unittest.mock import patch

import pytest

from stretch_mujoco.utils import FpsCounter


def test_zero_simulation_time_is_a_sample():
    with patch("stretch_mujoco.utils.time.perf_counter", return_value=0.0) as clock:
        counter = FpsCounter()
        clock.return_value = 1.0
        counter.tick(sim_time=0.0)
        assert counter.sim_to_real_ratio == 0.0
        assert counter.fps == 1.0


@pytest.mark.parametrize("restart", [0.0, 0.25])
def test_reset_starts_a_new_simulation_time_interval(restart):
    with patch("stretch_mujoco.utils.time.perf_counter", return_value=0.0) as clock:
        counter = FpsCounter()
        clock.return_value = 1.0
        counter.tick(sim_time=2.0)
        assert counter.sim_to_real_ratio == 2.0

        clock.return_value = 2.0
        counter.tick(sim_time=restart)
        assert counter.sim_to_real_ratio is None

        clock.return_value = 3.0
        counter.tick(sim_time=restart + 0.5)
        assert counter.sim_to_real_ratio == 0.5
