"""Ask grader models for a per-step validity probability on collected solutions."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from ai4stat.models import ChatClient, load_roster

GRADER_PROMPT = """Problem:
{statement}

Proposed solution, steps numbered from 0:
{steps}

For each step, give the probability (0 to 1) that the step is mathematically valid given the preceding steps.
Respond with a JSON list of numbers only, one per step."""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--problems", default=str(Path(__file__).with_name("problems") / "sample.jsonl"))
    ap.add_argument("--solutions", required=True)
    ap.add_argument("--graders", nargs="+", default=["gpt-5", "claude-opus", "deepseek-math-v2"])
    args = ap.parse_args()
    roster = load_roster()
    problems = {json.loads(l)["id"]: json.loads(l) for l in Path(args.problems).read_text().splitlines() if l.strip()}
    sols = [json.loads(l) for l in Path(args.solutions).read_text().splitlines() if l.strip()]
    for g in args.graders:
        client = ChatClient(roster[g])
        for s in sols:
            steps = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(s["steps"]))
            reply = client.complete([{"role": "user", "content": GRADER_PROMPT.format(
                statement=problems[s["problem_id"]]["statement"], steps=steps)}], temperature=0.0)[0]
            m = re.search(r"\[[^\[\]]*\]", reply)
            probs = json.loads(m.group(0)) if m else []
            for i, pv in enumerate(probs[: len(s["steps"])]):
                print(json.dumps({"problem_id": s["problem_id"], "solver": s["model"], "sample": s["sample"],
                                  "grader": g, "step_index": i, "p_valid": float(pv)}))


if __name__ == "__main__":
    main()
