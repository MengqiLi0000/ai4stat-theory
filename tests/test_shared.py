import math

from ai4stat.metrics import auroc, cohen_kappa, pass_at_k
from ai4stat.models import load_roster
from ai4stat.symcheck import equivalent, extract_boxed


def test_pass_at_k():
    assert pass_at_k(10, 0, 1) == 0.0
    assert pass_at_k(10, 10, 5) == 1.0
    assert math.isclose(pass_at_k(10, 3, 1), 0.3)
    assert math.isclose(pass_at_k(4, 1, 2), 0.5)


def test_auroc_and_kappa():
    assert auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert auroc([0.5, 0.5], [1, 0]) == 0.5
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert abs(cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-12


def test_symcheck():
    assert extract_boxed(r"so \boxed{\frac{a}{b^{2}}} done") == r"\frac{a}{b^{2}}"
    assert equivalent(r"\sigma\sqrt{2\log(p)}", "sigma*sqrt(2*log(p))", ["sigma", "p"])
    assert equivalent("log(1/delta)/(2*t^2)", "-log(delta)/(2*t**2)", ["t", "delta"])
    assert not equivalent("sigma*sqrt(log(p))", "sigma*sqrt(2*log(p))", ["sigma", "p"])


def test_roster_loads():
    roster = load_roster()
    for name in ["gpt-5", "o3", "claude-opus", "deepseek-r1", "gpt-oss-120b", "deepseek-prover-v2"]:
        assert name in roster
