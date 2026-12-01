"""Sample k completions per problem from roster models and report pass@k curves.

The central comparison is between pass@1 and pass@k (k up to 256) before and
after RLVR training. Gains confined to pass@1 indicate redistribution of
probability mass over solutions the base model already reaches; gains at
large k indicate expanded capability.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict

import numpy as np

from ai4stat.metrics import pass_at_k
from ai4stat.models import ChatClient, load_roster
from projects.p07_rlvr.generator import generate
from projects.p07_rlvr.reward import score


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", choices=["train", "heldout"], default="heldout")
    ap.add_argument("--problems", type=int, default=100)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()
    roster = load_roster()
    problems = generate(args.problems, args.split, seed=12345)
    for name in args.models:
        client = ChatClient(roster[name])
        by_family = defaultdict(list)
        for p in problems:
            outs = client.complete([{"role": "user", "content": p.prompt}],
                                   temperature=args.temperature, n=args.samples)
            c = int(sum(score(o, p.answer, p.symbols) for o in outs))
            by_family[p.family].append(c)
        report = {fam: {f"pass@{k}": float(np.mean([pass_at_k(args.samples, c, k) for c in cs]))
                        for k in args.ks if k <= args.samples}
                  for fam, cs in by_family.items()}
        print(json.dumps({"model": name, "split": args.split, "results": report}))


if __name__ == "__main__":
    main()
