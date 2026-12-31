import numpy as np
import pytest

from ab_testing_core import ABTestAnalyzer

ab = ABTestAnalyzer()


def test_t_statistic_matches_hand_calculation():
    a, b = [1, 2, 3, 4, 5], [3, 4, 5, 6, 7]
    res = ab.t_test(a, b, equal_var=True)
    assert res["statistic"] == pytest.approx(2.0)  # diff 2 / se 1
    assert res["p_value"] == pytest.approx(0.0805, abs=1e-4)
    assert res["cohens_d"] == pytest.approx(2 / np.sqrt(2.5))


def test_chi_square_matches_formula():
    res = ab.chi_square(10, 100, 20, 100, correction=False)
    pooled = 0.15
    z = 0.1 / np.sqrt(pooled * (1 - pooled) * 2 / 100)
    assert res["statistic"] == pytest.approx(z**2)


def test_mann_whitney_complete_separation():
    res = ab.mann_whitney([1, 2, 3], [4, 5, 6])
    assert res["statistic"] == 9 and res["rank_biserial"] == 1
    assert res["p_value"] == pytest.approx(0.1)


def test_bootstrap_and_power():
    rng = np.random.default_rng(0)
    boot = ab.bootstrap_ci(rng.normal(0, 1, 300), rng.normal(1, 1, 300), n_boot=1000)
    assert boot["ci"][0] < boot["difference"] < boot["ci"][1]
    assert ab.sample_size_means(0.5) == 64  # Cohen's standard table
    assert ab.power_means(0.5, 64) == pytest.approx(0.80, abs=0.01)


def test_invalid_input():
    with pytest.raises(ValueError):
        ab.chi_square(5, 3, 1, 10)
    with pytest.raises(ValueError):
        ab.t_test([1], [1, 2])
