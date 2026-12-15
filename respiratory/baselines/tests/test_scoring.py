import numpy as np

from respiratory.baselines.scoring import QUANTILES, bias, coverage, pinball_wis, wis


def test_wis_equals_pinball_identity():
    rng = np.random.default_rng(0)
    q = np.sort(rng.gamma(2, 10, size=(500, 23)), axis=1)
    y = rng.gamma(2, 10, size=500)
    assert np.allclose(wis(q, y), pinball_wis(q, y))


def test_wis_point_mass_is_scaled_abs_error():
    # all quantiles at m: every interval has width 0 and penalty 2/alpha * |y - m|, weighted by alpha/2
    m, y = 10.0, 13.0
    q = np.full((1, 23), m)
    expected = (0.5 * 3 + 11 * 3) / 11.5
    assert np.isclose(wis(q, np.array([y]))[0], expected)


def test_wis_against_normal_crps_limit():
    # for a well specified normal forecast WIS approaches CRPS (here sigma=1, y=mu: CRPS = (sqrt(2)-1)/sqrt(pi))
    from scipy.stats import norm
    q = norm.ppf(QUANTILES)[None]
    crps = (np.sqrt(2) - 1) / np.sqrt(np.pi)
    assert abs(wis(q, np.array([0.0]))[0] - crps) / crps < 0.1


def test_coverage_and_bias():
    q = np.linspace(0, 22, 23)[None]          # q at level index = value
    assert coverage(q, np.array([11.0]), 0.5)[0] == 1
    assert coverage(q, np.array([0.5]), 0.95)[0] == 0
    assert bias(q, np.array([11.0]))[0] == 0
    assert bias(q, np.array([-5.0]))[0] == 1
    assert bias(q, np.array([50.0]))[0] == -1
