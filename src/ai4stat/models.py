"""Unified chat interface over the model roster in ``configs/models.yaml``.

Two adapters cover the roster: an OpenAI-compatible adapter (OpenAI, Gemini,
xAI, DeepSeek, Moonshot, and any vLLM/SGLang server hosting open weights) and
an Anthropic Messages adapter. Calls are plain HTTP so that no provider SDK is
required.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROSTER = ROOT / "configs" / "models.yaml"


@dataclass
class ModelSpec:
    name: str
    group: str
    provider: str
    model: str
    key_env: str
    base_url: Optional[str] = None
    extra: Dict = field(default_factory=dict)


def load_roster(path: Path = DEFAULT_ROSTER) -> Dict[str, ModelSpec]:
    raw = yaml.safe_load(Path(path).read_text())
    roster: Dict[str, ModelSpec] = {}
    for group, entries in raw.items():
        for name, cfg in entries.items():
            cfg = dict(cfg)
            roster[name] = ModelSpec(
                name=name,
                group=group,
                provider=cfg.pop("provider"),
                model=cfg.pop("model"),
                key_env=cfg.pop("key_env"),
                base_url=cfg.pop("base_url", None),
                extra=cfg,
            )
    return roster


def select(roster: Dict[str, ModelSpec], names: Optional[List[str]] = None,
           groups: Optional[List[str]] = None) -> List[ModelSpec]:
    specs = list(roster.values())
    if groups:
        specs = [s for s in specs if s.group in groups]
    if names:
        missing = set(names) - set(roster)
        if missing:
            raise KeyError(f"unknown models: {sorted(missing)}")
        specs = [roster[n] for n in names]
    return specs


class ChatClient:
    """Minimal synchronous chat client with retry on transient errors."""

    def __init__(self, spec: ModelSpec, timeout: float = 600.0, max_retries: int = 4):
        self.spec = spec
        self.timeout = timeout
        self.max_retries = max_retries
        self.api_key = os.environ.get(spec.key_env, "")

    def complete(self, messages: List[Dict[str, str]], temperature: Optional[float] = None,
                 max_tokens: int = 8192, n: int = 1) -> List[str]:
        if self.spec.provider == "openai":
            return [self._openai(messages, temperature, max_tokens) for _ in range(n)]
        if self.spec.provider == "anthropic":
            return [self._anthropic(messages, temperature, max_tokens) for _ in range(n)]
        raise ValueError(f"unknown provider {self.spec.provider}")

    def _post(self, url: str, headers: Dict[str, str], payload: Dict) -> Dict:
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            r = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                time.sleep(delay)
                delay *= 2
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError("unreachable")

    def _openai(self, messages, temperature, max_tokens) -> str:
        base = self.spec.base_url or "https://api.openai.com/v1"
        payload: Dict = {"model": self.spec.model, "messages": messages,
                         "max_completion_tokens": max_tokens}
        if temperature is not None:
            payload["temperature"] = temperature
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        data = self._post(f"{base.rstrip('/')}/chat/completions", headers, payload)
        return data["choices"][0]["message"]["content"] or ""

    def _anthropic(self, messages, temperature, max_tokens) -> str:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        payload: Dict = {"model": self.spec.model, "messages": turns, "max_tokens": max_tokens}
        if system:
            payload["system"] = system
        if temperature is not None:
            payload["temperature"] = temperature
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        base = self.spec.base_url or "https://api.anthropic.com/v1"
        data = self._post(f"{base.rstrip('/')}/messages", headers, payload)
        return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
