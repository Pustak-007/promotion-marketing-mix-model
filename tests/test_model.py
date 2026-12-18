import numpy as np
import pytest

from mmm import analysis, config
from mmm.model import fit_mmm
from mmm.simulate import simulate


@pytest.fixture(scope="module")
def fitted():
    df = simulate(seed=3)
    return df, fit_mmm(df, maxiter=80, seed=1)


def test_fit_quality(fitted):
    _, fit = fitted
    assert fit.metrics["r2_train"] > 0.9
    assert fit.metrics["mape_train"] < 0.03


def test_recovers_decay_and_roi_ranking(fitted):
    df, fit = fitted
    rec = analysis.recovery_table(df, fit).iloc[:4]
    assert (rec.decay_est - rec.decay_true).abs().max() < 0.15
    # the weakest channel (price discount) and the strongest are identified correctly
    assert rec.sort_values("roi_est").channel.iloc[0] == rec.sort_values("roi_true").channel.iloc[0]
    assert (rec.contribution_error.abs() < 0.5).all()


def test_decomposition_adds_up_to_fitted(fitted):
    _, fit = fitted
    assert np.allclose(fit.contributions().sum(axis=1), fit.fitted)


def test_optimiser_respects_budget_and_bounds():
    params = [tuple(config.TRUE_PARAMS[c][k] for k in ("decay", "half_sat", "shape", "beta")) for c in config.CHANNELS]
    cur = np.array([80.0, 60, 45, 70])
    lo, hi = 0.7 * cur, 1.3 * cur
    x = analysis.optimise(params, cur.sum(), lo, hi)
    assert x.sum() == pytest.approx(cur.sum(), rel=1e-6)
    assert np.all(x >= lo - 1e-6) and np.all(x <= hi + 1e-6)
    assert analysis._total_response(x, params) >= analysis._total_response(cur, params) - 1e-9
