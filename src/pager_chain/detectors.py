"""Detectors and verifiers for chain labels.

A detector maps a text to a Detection (score in [0, 1], ok). The same interface serves as
the verifier after a declassifier.

Included here:
  RuleDetector       Paper 1's rule-based PII patterns (author-written), unchanged.
  RecordedDetector   replays recorded responses from a cache file in the gate's format
                     (Presidio analyzer or LLM classifier). Used to reproduce the gate
                     results without Presidio or Ollama, and for any rerun from a record.
  RecordedDeidentifier  replays recorded Presidio anonymizer outputs the same way.

Live Presidio and LLM adapters are added when a run needs new calls (for example a new
corpus); they must produce records in the same format, so replay keeps working.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from src.pager_chain.models import Detection


class Detector(Protocol):
    name: str

    def score(self, text: str) -> Detection: ...


class RecordMissing(KeyError):
    """No recorded response for this text: a replay run must not silently invent one."""


class RuleDetector:
    """Paper 1 QueryAnalyzer PII patterns: score 1.0 if any pattern matches, else 0.0."""

    name = "rule"

    def __init__(self) -> None:
        from src.pager.query_analyzer import QueryAnalyzer   # Paper 1 code, unchanged
        self._qa = QueryAnalyzer()

    def score(self, text: str) -> Detection:
        return Detection(score=1.0 if self._qa._detect_pii(text) else 0.0)


def _records(path: str | Path):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            yield json.loads(line)


def _valid_classifier(o) -> bool:
    """Same acceptance rule as the gate: phi bool, p_phi number in [0, 1], identifiers list."""
    return (isinstance(o, dict) and isinstance(o.get("phi"), bool)
            and isinstance(o.get("p_phi"), (int, float)) and not isinstance(o.get("p_phi"), bool)
            and 0.0 <= float(o["p_phi"]) <= 1.0 and isinstance(o.get("identifiers"), list))


def _parse_classifier(content) -> dict | None:
    try:
        obj = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None
    return obj if _valid_classifier(obj) else None


class RecordedDetector:
    """Replays a detector from recorded responses.

    kind="presidio": score = max entity score of the recorded analyzer results (0 if none).
    kind="llm": score = p_phi of the last recorded attempt; an attempt that does not parse
    gives score 1.0 with ok=False (the gate's rule for unusable answers).
    """

    def __init__(self, path: str | Path, kind: str, think: bool | None = None, name: str | None = None):
        if kind not in ("presidio", "llm"):
            raise ValueError("kind must be 'presidio' or 'llm'")
        if kind == "llm" and think is None:
            raise ValueError("think must be given for an LLM detector")
        self.kind, self.think = kind, think
        self.name = name or (kind if kind == "presidio" else ("llm_on" if think else "llm_off"))
        self._by_text: dict[str, Detection] = {}
        for rec in _records(path):
            km = rec.get("key_material", {})
            if kind == "presidio" and km.get("kind") == "presidio_analyze":
                s = max((r["score"] for r in rec["results"]), default=0.0)
                self._by_text[km["text"]] = Detection(score=float(s))
            elif (kind == "llm" and km.get("kind") == "llm" and km.get("role") == "classifier"
                  and km.get("think") == think):
                parsed = _parse_classifier(rec["attempts"][-1]["content"])
                self._by_text[km["values"]["text"]] = (
                    Detection(score=float(parsed["p_phi"])) if parsed else Detection(score=1.0, ok=False))

    def __len__(self) -> int:
        return len(self._by_text)

    def score(self, text: str) -> Detection:
        try:
            return self._by_text[text]
        except KeyError:
            raise RecordMissing(f"{self.name}: no recorded response for this text") from None


class RecordedDeidentifier:
    """Replays recorded Presidio anonymizer outputs (text in, de-identified text out)."""

    name = "presidio_anonymizer"

    def __init__(self, path: str | Path):
        self._by_text = {rec["key_material"]["text"]: rec["output"] for rec in _records(path)
                         if rec.get("key_material", {}).get("kind") == "presidio_anonymize"}

    def __call__(self, text: str) -> str:
        try:
            return self._by_text[text]
        except KeyError:
            raise RecordMissing("no recorded de-identification for this text") from None
