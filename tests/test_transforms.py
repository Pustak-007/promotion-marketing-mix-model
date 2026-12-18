import numpy as np
import pytest

from mmm.transforms import geometric_adstock, hill, hill_derivative, steady_state_response


def test_adstock_zero_decay_is_identity():
    x = np.array([5.0, 0, 3, 0, 1])
    assert np.allclose(geometric_adstock(x, 0.0), x)


def test_adstock_impulse_decays_geometrically():
    x = np.zeros(10)
    x[0] = 100
    a = geometric_adstock(x, 0.5)
    assert np.allclose(a[:4], [100, 50, 25, 12.5])


def test_adstock_long_run_multiplier():
    a = geometric_adstock(np.full(500, 10.0), 0.6)
    assert a[-1] == pytest.approx(10 / (1 - 0.6))


def test_hill_half_saturation_and_monotone():
    assert hill(np.array([50.0]), 50, 2.0)[0] == pytest.approx(0.5)
    y = hill(np.linspace(0, 500, 200), 50, 1.5)
    assert np.all(np.diff(y) >= 0) and y[0] == 0 and y[-1] < 1


@pytest.mark.parametrize("shape", [0.8, 1.0, 2.5])
def test_hill_derivative_matches_finite_difference(shape):
    x, h = 40.0, 1e-4
    fd = (hill(np.array([x + h]), 60, shape) - hill(np.array([x - h]), 60, shape)) / (2 * h)
    assert hill_derivative(np.array([x]), 60, shape)[0] == pytest.approx(fd[0], rel=1e-5)


def test_steady_state_response_matches_simulated_adstock():
    decay, k, s, beta, spend = 0.4, 80, 1.3, 200, 30
    long_run = beta * hill(geometric_adstock(np.full(300, spend), decay), k, s)[-1]
    assert steady_state_response(spend, decay, k, s, beta) == pytest.approx(long_run)
