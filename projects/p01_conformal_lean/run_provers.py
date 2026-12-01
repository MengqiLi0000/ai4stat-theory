"""Prover harness: attempt each `sorry` node of a Lean lemma DAG with each model.

For every (model, lemma) pair the harness samples up to ``budget`` candidate
proofs, splices each into a copy of the source file in place of that lemma's
`sorry`, and checks it with ``lake env lean``. Dependencies are available as
already-stated lemmas, so each node is evaluated in isolation; this measures
per-node closure rather than end-to-end proving. Optional planner models
(e.g. GPT-5, Claude Opus) propose a proof sketch that is prepended to the
prover prompt.

Shared by Projects 01, 03 and 05 via ``--dag``.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional

from ai4stat.models import ChatClient, load_roster

ROOT = Path(__file__).resolve().parents[2]
LEAN_DIR = ROOT / "lean"
CODE_BLOCK = re.compile(r"```(?:lean4?|)\s*\n(.*?)```", re.S)


def lemma_span(src: str, name: str):
    """Return (start, end) of the `:= by\n  sorry` body belonging to theorem ``name``."""
    m = re.search(rf"theorem {re.escape(name)}\b", src)
    if not m:
        raise KeyError(name)
    s = src.index("sorry", m.end())
    return s, s + len("sorry")


def statement(src: str, name: str) -> str:
    m = re.search(rf"(/--.*?-/\s*)?theorem {re.escape(name)}\b.*?:= by", src, re.S)
    return m.group(0) if m else ""


def extract_tactics(reply: str) -> Optional[str]:
    blocks = CODE_BLOCK.findall(reply)
    if not blocks:
        return None
    body = blocks[-1]
    if ":= by" in body:
        body = body.split(":= by", 1)[1]
    lines = [l for l in body.splitlines() if l.strip()]
    if not lines:
        return None
    indent = min(len(l) - len(l.lstrip()) for l in lines)
    return "\n".join("  " + l[indent:] for l in lines).lstrip()


def check(src: str, timeout: int = 300) -> bool:
    with tempfile.NamedTemporaryFile("w", suffix=".lean", dir=LEAN_DIR, delete=False) as f:
        f.write(src)
        path = Path(f.name)
    try:
        r = subprocess.run(["lake", "env", "lean", str(path)], cwd=LEAN_DIR,
                           capture_output=True, text=True, timeout=timeout)
        out = r.stdout + r.stderr
        return r.returncode == 0 and "error" not in out
    except subprocess.TimeoutExpired:
        return False
    finally:
        path.unlink(missing_ok=True)


def attempt(src: str, name: str, prover: ChatClient, budget: int,
            planner: Optional[ChatClient] = None) -> Dict:
    stmt = statement(src, name)
    sketch = ""
    if planner is not None:
        sketch = planner.complete([{"role": "user", "content":
            "Give a concise informal proof plan, naming relevant Mathlib lemmas, for this Lean 4 theorem:\n\n"
            + stmt}], max_tokens=4000)[0]
    prompt = ("Complete the following Lean 4 + Mathlib proof. Earlier lemmas in the file may be used.\n\n"
              f"```lean\n{src[: src.index(stmt)]}{stmt}\n```\n"
              + (f"\nProof plan:\n{sketch}\n" if sketch else "")
              + "\nReturn only the tactic proof in a ```lean block.")
    s, e = lemma_span(src, name)
    for k in range(1, budget + 1):
        reply = prover.complete([{"role": "user", "content": prompt}], temperature=1.0)[0]
        tactics = extract_tactics(reply)
        if tactics and "sorry" not in tactics and check(src[:s] + tactics + src[e:]):
            return {"lemma": name, "closed": True, "samples_used": k, "proof": tactics}
    return {"lemma": name, "closed": False, "samples_used": budget}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dag", default=str(Path(__file__).with_name("lemma_dag.json")))
    ap.add_argument("--provers", nargs="+", default=["deepseek-prover-v2", "goedel-prover-v2", "kimina-prover"])
    ap.add_argument("--planner", default=None, help="optional roster name, e.g. gpt-5 or claude-opus")
    ap.add_argument("--budget", type=int, default=32)
    args = ap.parse_args()
    dag = json.loads(Path(args.dag).read_text())
    src = (ROOT / dag["file"]).read_text()
    roster = load_roster()
    planner = ChatClient(roster[args.planner]) if args.planner else None
    for p in args.provers:
        client = ChatClient(roster[p])
        for node in dag["nodes"]:
            res = attempt(src, node["name"], client, args.budget, planner)
            print(json.dumps({"prover": p, "planner": args.planner, "kind": node["kind"], **res}))


if __name__ == "__main__":
    main()
