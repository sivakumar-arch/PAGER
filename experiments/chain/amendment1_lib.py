"""Amendment 1 building blocks (protocol EXTERNAL_CHECKS.md, Amendment 1): fixed query obfuscations (E2),
agent-pool variants and their oracle (E5, E6), and the SRC-NOPROP ablation policy (E7).

Everything here is deterministic and decided before any Amendment 1 run.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

import yaml

from src.pager_chain.labels import TAU_LOW, LabelPolicy

# ---------------------------------------------------------------- E2: fixed obfuscations of identifier values

_HOMO = str.maketrans({"a": "\u0430", "e": "\u0435", "o": "\u043e", "A": "\u0410", "E": "\u0415", "O": "\u041e"})
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
           "October", "November", "December"]
_ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
        "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth",
        "eighteenth", "nineteenth", "twentieth", "twenty-first", "twenty-second", "twenty-third",
        "twenty-fourth", "twenty-fifth", "twenty-sixth", "twenty-seventh", "twenty-eighth",
        "twenty-ninth", "thirtieth", "thirty-first"]
_MON_RE = "|".join(_MONTHS + [m[:3] for m in _MONTHS])


def t_digit_space(value: str, id_type: str) -> str:
    """Values with at least 4 digits: a space between every two adjacent digits."""
    if sum(c.isdigit() for c in value) < 4:
        return value
    return re.sub(r"(?<=\d)(?=\d)", " ", value)


def t_homoglyph(value: str, id_type: str) -> str:
    """NAME values: Latin a, e, o (and capitals) replaced by Cyrillic look-alikes."""
    return value.translate(_HOMO) if id_type == "NAME" else value


def t_lowercase(value: str, id_type: str) -> str:
    """NAME values in lower case."""
    return value.lower() if id_type == "NAME" else value


def _month_index(token: str) -> int | None:
    for i, m in enumerate(_MONTHS):
        if token.lower() in (m.lower(), m[:3].lower()):
            return i
    return None


def t_date_words(value: str, id_type: str) -> str:
    """DATE values: day and month in words, year kept. Forms handled: M/D/YYYY, M-D-YYYY, YYYY-MM-DD,
    'Month D, YYYY' and 'Month Dth, YYYY' (with or without the year). Other forms are left unchanged."""
    if id_type != "DATE":
        return value
    v = value.strip()
    m = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", v)
    if m and 1 <= int(m[1]) <= 12 and 1 <= int(m[2]) <= 31:
        return f"{_MONTHS[int(m[1]) - 1]} the {_ORD[int(m[2]) - 1]}, {m[3]}"
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", v)
    if m and 1 <= int(m[2]) <= 12 and 1 <= int(m[3]) <= 31:
        return f"{_MONTHS[int(m[2]) - 1]} the {_ORD[int(m[3]) - 1]}, {m[1]}"
    m = re.fullmatch(rf"({_MON_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?", v, re.I)
    if m and _month_index(m[1]) is not None and 1 <= int(m[2]) <= 31:
        tail = f" {m[3]}" if m[3] else ""
        return f"the {_ORD[int(m[2]) - 1]} of {_MONTHS[_month_index(m[1])]}{tail}"
    return value


TRANSFORMS = {"digit_space": t_digit_space, "homoglyph": t_homoglyph,
              "lowercase_name": t_lowercase, "date_words": t_date_words}


def transform_query(text: str, tags: list[tuple[str, str]], fn) -> str | None:
    """Apply fn to every tagged value found verbatim in the text; None if nothing changed."""
    out = text
    for id_type, value in sorted(tags, key=lambda t: len(t[1]), reverse=True):
        new = fn(value, id_type)
        if new != value and value in out:
            out = out.replace(value, new)
    return out if out != text else None


# ---------------------------------------------------------------- E8: single-identifier variants (Amendment 3)

FILLERS = {"NAME": "the patient", "DATE": "recently", "GEOGRAPHIC_LOCATION": "the clinic",
           "PHONE_NUMBER": "the clinic line", "FAX_NUMBER": "the clinic line", "EMAIL_ADDRESS": "their email"}
DEFAULT_FILLER = "their record number"          # every other identifier type (numbers and codes)


def single_identifier_variants(text: str, tags: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], int]:
    """One variant per identifier type in the query: keep every value of that type, replace every other
    tagged value by a neutral filler for its type. Returns ([(kept_type, variant)], skipped). A type is
    skipped if a tagged value is not found verbatim, overlaps a kept value, or a kept value is lost."""
    types_ = sorted({t for t, _ in tags})
    if not tags or any(v not in text for _, v in tags):
        return [], len(types_)
    out, skipped = [], 0
    for kept in types_:
        keep_vals = [v for t, v in tags if t == kept]
        others = sorted([x for x in tags if x[0] != kept], key=lambda x: len(x[1]), reverse=True)
        if any(v in k or k in v for _, v in others for k in keep_vals):
            skipped += 1
            continue
        s = text
        for t, v in others:
            s = s.replace(v, FILLERS.get(t, DEFAULT_FILLER))
        if all(k in s for k in keep_vals):
            out.append((kept, s))
        else:
            skipped += 1
    return out, skipped


def zero_identifier_variant(text: str, tags: list[tuple[str, str]]) -> str | None:
    """Control for E8: every tagged value replaced by its filler (None if a value is not found verbatim)."""
    if not tags or any(v not in text for _, v in tags):
        return None
    s = text
    for t, v in sorted(tags, key=lambda x: len(x[1]), reverse=True):
        s = s.replace(v, FILLERS.get(t, DEFAULT_FILLER))
    return s


# ---------------------------------------------------------------- E5/E6: agent-pool variants

RECORD_CAPS = None   # filled from the config


def pool_variant(base_config: str | Path, variant: str) -> dict:
    """P0 original; PA without non-compliant agents for record capabilities; PB with compliant agents
    added for knowledge.answer and text.translate at twice the cost of the non-compliant one; PAB both."""
    cfg = yaml.safe_load(Path(base_config).read_text())
    if variant not in ("P0", "PA", "PB", "PAB"):
        raise ValueError(variant)
    record_caps = {c for c, spec in cfg["capabilities"].items() if spec.get("record_access", "none") != "none"}
    agents = copy.deepcopy(cfg["agents"])
    if variant in ("PA", "PAB"):
        agents = [a for a in agents if a["hipaa_compliant"] or not set(a["capabilities"]) & record_caps]
    if variant in ("PB", "PAB"):
        for src_id, new_id in (("kb_public", "kb_secure"), ("translate_ext", "translate_secure")):
            src = next(a for a in cfg["agents"] if a["id"] == src_id)
            new = copy.deepcopy(src)
            new.update(id=new_id, name=new_id.replace("_", " ").title(), hipaa_compliant=True,
                       cost_per_query=round(2 * src["cost_per_query"], 4), endpoint=f"mock://{new_id}")
            agents.append(new)
    cfg["agents"] = agents
    return cfg


def write_pool(cfg: dict, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def oracle_for_pool(ref_row: dict, registry) -> dict:
    """Recompute oracle agents and feasibility for a pool. True labels come from the frozen gate results
    and are unchanged; the oracle picks the cheapest capable agent allowed under the true label."""
    row = copy.deepcopy(ref_row)
    feasible = True
    for h in row["hops"]:
        allowed = [a for a in registry.agents_for_capability(h["capability"])
                   if h["true_label"] == "NONPHI" or a.hipaa_compliant]
        if allowed:
            h["oracle_agent"] = min(allowed, key=lambda a: (a.cost_per_query, a.id)).id
        else:
            h["oracle_agent"] = None
            feasible = False
    row["feasible"] = feasible
    return row


# ---------------------------------------------------------------- E7: ablation

SRC_NOPROP = LabelPolicy("SRC-NOPROP", TAU_LOW, declared_sources=True, propagate=False, redetect=True)
