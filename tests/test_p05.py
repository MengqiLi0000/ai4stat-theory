import numpy as np

from projects.p05_lasso_lean.numeric_check import trial


def test_lasso_bound_holds_on_good_event():
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(40):
        good, err, bound = trial(300, 60, 4, 1.0, rng)
        if good:
            checked += 1
            assert err <= bound + 1e-8
    assert checked > 20
