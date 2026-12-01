import numpy as np

from projects.p06_frames.frames import coherence, frame_potential, harmonic_frame, random_gaussian, welch_bound


def test_difference_set_frame_is_etf():
    F = harmonic_frame(7, [1, 2, 4])          # (7,3,1) Singer difference set
    assert np.isclose(coherence(F), welch_bound(3, 7))
    assert np.isclose(frame_potential(F), 7 ** 2 / 3)


def test_random_frame_respects_welch():
    for d, N in [(4, 10), (6, 20)]:
        assert coherence(random_gaussian(d, N)) >= welch_bound(d, N) - 1e-12


def test_evaluator_runs():
    from projects.p06_frames.evaluator import evaluate
    res = evaluate("projects/p06_frames/initial_program.py")
    assert res["mean_ratio"] >= 1.0 - 1e-9
    assert np.isclose(res["3x7"], 1.0)
