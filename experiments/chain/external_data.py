"""Loaders, PHI category map and sampling for the external checks (protocol: EXTERNAL_CHECKS.md).

Nothing here prints or returns text outside the caller's process. Functions return structured
objects for the run script, which writes per-item records only to a working directory outside
the repository and writes only aggregate counts into it.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

SAMPLE_SEED = 20261224
MAX_PHI_NOTES = 1000
NO_PHI_NOTES = 200

_REC = re.compile(r"START_OF_RECORD=([^|\n]*)\|\|\|\|([^|\n]*)\|\|\|\|(.*?)\|\|\|\|END_OF_RECORD", re.S)
_TAG = re.compile(r"\[\*\*(.*?)\*\*\]", re.S)


def tag_label(body: str) -> str:
    """Tag category with record-specific digits removed (as in the format probe)."""
    s = re.sub(r"\s+", " ", re.sub(r"\d+", "", body)).strip()
    return s[:40] if s else "<empty>"


def tag_class(label: str) -> str:
    """Fixed before any run (protocol section 2.3).

    clinician: labels that say clinician ("Doctor ...", "... (MD)", "... (STitle)").
    facility:  "Hospital", "Wardname".
    patient:   everything else, including ambiguous labels (conservative: the verifier must catch them).
    """
    if label.startswith("Doctor") or "(MD)" in label or "(STitle)" in label:
        return "clinician"
    if label in ("Hospital", "Wardname"):
        return "facility"
    return "patient"


@dataclass
class Span:
    label: str
    cls: str
    value: str


@dataclass
class Note:
    key: str                      # "patient|note" record identifiers of the corpus (indices, not PHI)
    text: str
    spans: list[Span] = field(default_factory=list)


def load_physionet(folder: str | Path) -> list[Note]:
    d = Path(folder).expanduser()
    text = (d / "id.text").read_text(errors="replace")
    res = (d / "id.res").read_text(errors="replace")
    rt, rr = _REC.findall(text), _REC.findall(res)
    if len(rt) != len(rr) or not rt:
        raise ValueError(f"record count mismatch or no records: {len(rt)} vs {len(rr)}")
    notes = []
    for (p1, n1, body_t), (p2, n2, body_r) in zip(rt, rr):
        if (p1, n1) != (p2, n2):
            raise ValueError("record keys out of order")
        parts = _TAG.split(body_r)
        literals, tags = parts[0::2], parts[1::2]
        m = re.fullmatch("(.+?)".join(re.escape(x) for x in literals), body_t, re.S)
        if not m:
            raise ValueError(f"record {p1}|{n1} does not align")
        spans = [Span(tag_label(t), tag_class(tag_label(t)), v.strip()) for t, v in zip(tags, m.groups())]
        notes.append(Note(key=f"{p1}|{n1}", text=body_t, spans=spans))
    return notes


def sample_notes(notes: list[Note], seed: int = SAMPLE_SEED) -> list[Note]:
    """All notes with at least one tag (capped at MAX_PHI_NOTES, random by seed) plus NO_PHI_NOTES without tags."""
    rng = random.Random(seed)
    with_tags = sorted((n for n in notes if n.spans), key=lambda n: n.key)
    without = sorted((n for n in notes if not n.spans), key=lambda n: n.key)
    if len(with_tags) > MAX_PHI_NOTES:
        with_tags = sorted(rng.sample(with_tags, MAX_PHI_NOTES), key=lambda n: n.key)
    picked = sorted(rng.sample(without, min(NO_PHI_NOTES, len(without))), key=lambda n: n.key)
    return with_tags + picked


@dataclass
class Query:
    qid: int
    text: str
    tags: list[tuple[str, str]]   # (identifier_type, value)

    @property
    def phi(self) -> bool:
        return bool(self.tags)


def load_asq(path: str | Path) -> list[Query]:
    raw = Path(path).expanduser().read_text(encoding="utf-8")
    blocks = [b for b in raw.split("===QUERY===") if b.strip()]
    out = []
    for i, b in enumerate(blocks):
        if "===PHI_TAGS===" not in b:
            raise ValueError(f"block {i} has no PHI_TAGS section")
        q, tags = b.split("===PHI_TAGS===", 1)
        parsed = []
        for line in tags.splitlines():
            line = line.strip()
            if line:
                o = json.loads(line)
                parsed.append((str(o["identifier_type"]), str(o["value"])))
        out.append(Query(qid=i, text=q.strip(), tags=parsed))
    return out
