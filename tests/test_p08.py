import numpy as np

from projects.p08_rmt import simulate, theory
from projects.p08_rmt.loop import TASKS, falsify


def test_bbp_simulation_matches_theory():
    rng = np.random.default_rng(0)
    for ell, gamma in [(4.0, 0.5), (1.2, 0.5)]:
        lam, ov = simulate.spiked_top(ell, 800, int(gamma * 800), 3, rng)
        assert abs(lam - theory.bbp_top_eigenvalue(ell, gamma)) / theory.bbp_top_eigenvalue(ell, gamma) < 0.05
        assert abs(ov - theory.bbp_overlap(ell, gamma)) < 0.08


def test_ridgeless_simulation_matches_theory():
    rng = np.random.default_rng(1)
    for gamma in [0.5, 2.0, 4.0]:
        sim = simulate.ridgeless(300, int(gamma * 300), 1.0, 0.5, 8, rng)
        th = theory.ridgeless_risk(gamma, 1.0, 0.5)
        assert abs(sim - th) / th < 0.15


def test_mp_density_normalized():
    g = np.linspace(0, 4, 40001)
    assert abs(np.trapz(theory.marchenko_pastur_pdf(g, 0.5), g) - 1) < 1e-3


def test_falsify_accepts_truth_and_rejects_error():
    task = TASKS["bbp_eigenvalue"]
    assert all(e["consistent"] for e in falsify("ell*(1 + gamma/(ell - 1))", task))
    assert not all(e["consistent"] for e in falsify("ell + gamma", task))
