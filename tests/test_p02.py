import numpy as np

from projects.p02_kde_bandwidth import densities as D
from projects.p02_kde_bandwidth.selectors import BASELINES


def test_densities_integrate_to_one():
    g = np.linspace(-12, 12, 24001)
    for name in D.MARRON_WAND:
        assert abs(np.trapz(D.get(name).pdf(g), g) - 1) < 1e-6


def test_selectors_near_normal_optimum():
    # AMISE-optimal bandwidth for N(0,1) with Gaussian kernel is (4/3)^{1/5} n^{-1/5}.
    rng = np.random.default_rng(1)
    n = 800
    h_opt = (4 / 3) ** 0.2 * n ** -0.2
    x = rng.standard_normal(n)
    for name, f in BASELINES.items():
        assert 0.5 * h_opt < f(x) < 1.6 * h_opt, name


def test_evaluator_runs():
    from projects.p02_kde_bandwidth.evaluator import evaluate
    import pathlib
    res = evaluate(str(pathlib.Path("projects/p02_kde_bandwidth/initial_program.py")))
    assert abs(res["train_score"]) < 1e-12  # seed program is Silverman itself
