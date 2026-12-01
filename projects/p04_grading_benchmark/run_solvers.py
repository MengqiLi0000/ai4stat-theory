"""Collect step-segmented solutions from roster models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai4stat.models import ChatClient, load_roster

SOLVER_PROMPT = ("Solve the following graduate-level statistics problem. Write a rigorous solution as a sequence "
                 "of steps separated by blank lines, each step making one logical move.\n\n{statement}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--problems", default=str(Path(__file__).with_name("problems") / "sample.jsonl"))
    ap.add_argument("--models", nargs="+", default=["gpt-5", "o3", "claude-opus", "gemini-2.5-pro",
                                                    "deepseek-math-v2", "qwen3-235b"])
    ap.add_argument("--samples", type=int, default=4)
    args = ap.parse_args()
    roster = load_roster()
    problems = [json.loads(l) for l in Path(args.problems).read_text().splitlines() if l.strip()]
    for name in args.models:
        client = ChatClient(roster[name])
        for p in problems:
            outs = client.complete([{"role": "user", "content": SOLVER_PROMPT.format(**p)}],
                                   temperature=0.7, n=args.samples)
            for i, o in enumerate(outs):
                steps = [s.strip() for s in o.split("\n\n") if s.strip()]
                print(json.dumps({"problem_id": p["id"], "model": name, "sample": i, "steps": steps}))


if __name__ == "__main__":
    main()
