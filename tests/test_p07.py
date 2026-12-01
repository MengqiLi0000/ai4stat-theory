import json

from projects.p07_rlvr.generator import FAMILIES, HELDOUT_FAMILIES, generate
from projects.p07_rlvr.prepare_simplerl import rows
from projects.p07_rlvr.reward import compute_score, score


def test_reference_answers_score_one():
    import random
    r = random.Random(0)
    for fam, make in FAMILIES.items():
        p = make(r)
        assert score(f"... \\boxed{{{p.answer}}}", p.answer, p.symbols) == 1.0, fam


def test_wrong_answer_scores_zero():
    p = generate(1, "train", seed=3)[0]
    assert score("\\boxed{42*t}", p.answer, p.symbols) == 0.0
    assert score("no box", p.answer, p.symbols) == 0.0


def test_split_disjoint():
    assert {p.family for p in generate(200, "train")}.isdisjoint(HELDOUT_FAMILIES)
    assert {p.family for p in generate(200, "heldout")} <= HELDOUT_FAMILIES


def test_verl_row_roundtrip():
    row = next(rows("train", 1, 0))
    gt = row["reward_model"]["ground_truth"]
    assert compute_score(row["data_source"], "\\boxed{" + json.loads(gt)["answer"] + "}", gt) == 1.0
