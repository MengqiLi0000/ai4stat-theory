"""Symbolic answer extraction and equivalence checking.

Used as the verifiable reward in Project 07 and as the formula parser in
Project 08. Equivalence is decided symbolically when possible and otherwise by
randomized numerical evaluation on the positive orthant.
"""
from __future__ import annotations

import random
import re
from typing import Dict, Iterable, Optional

import sympy as sp
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application,
                                        parse_expr, standard_transformations)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_BOXED = re.compile(r"\\boxed\{")


def extract_boxed(text: str) -> Optional[str]:
    """Return the content of the last ``\\boxed{...}``, honouring nested braces."""
    starts = [m.end() for m in _BOXED.finditer(text)]
    if not starts:
        return None
    i = starts[-1]
    depth, j = 1, i
    while j < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
    return text[i:j - 1].strip() if depth == 0 else None


_GREEK = {"sigma": "sigma", "delta": "delta", "epsilon": "epsilon", "varepsilon": "epsilon",
          "lambda": "lambda_", "gamma": "gamma", "ell": "ell", "kappa": "kappa", "pi": "pi",
          "mu": "mu", "alpha": "alpha", "beta": "beta", "theta": "theta"}


def _latex_to_sympy_str(s: str) -> str:
    s = s.replace("\\left", "").replace("\\right", "").replace("\\,", "").replace("\\cdot", "*")
    for _ in range(3):  # innermost first, so nested fractions and roots resolve
        s = re.sub(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}", r" ((\1)/(\2)) ", s)
        s = re.sub(r"\\sqrt\{([^{}]*)\}", r" sqrt(\1) ", s)
    for fn in ("log", "ln", "exp"):
        s = s.replace("\\" + fn, " log " if fn == "ln" else f" {fn} ")
    s = re.sub(r"\\([A-Za-z]+)", lambda m: f" {_GREEK.get(m.group(1), m.group(1))} ", s)
    return s.replace("{", "(").replace("}", ")")


def parse(s: str, symbols: Iterable[str] = ()) -> sp.Expr:
    local: Dict[str, sp.Symbol] = {name: sp.Symbol(name, positive=True) for name in symbols}
    return parse_expr(_latex_to_sympy_str(s), local_dict=local, transformations=_TRANSFORMS)


def equivalent(candidate: str, reference: str, symbols: Iterable[str] = (),
               trials: int = 12, rtol: float = 1e-6, seed: int = 0) -> bool:
    """True if ``candidate`` and ``reference`` define the same function."""
    symbols = list(symbols)
    try:
        a, b = parse(candidate, symbols), parse(reference, symbols)
    except Exception:
        return False
    try:
        if sp.simplify(a - b) == 0:
            return True
    except Exception:
        pass
    free = sorted(a.free_symbols | b.free_symbols, key=str)
    rng = random.Random(seed)
    for _ in range(trials):
        point = {s: sp.Float(rng.uniform(1.5, 9.0)) for s in free}
        try:
            va, vb = complex(a.evalf(subs=point)), complex(b.evalf(subs=point))
        except Exception:
            return False
        if abs(va - vb) > rtol * max(1.0, abs(vb)):
            return False
    return True
