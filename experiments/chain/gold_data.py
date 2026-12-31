"""Official gold standard for the PhysioNet check (Amendment 2): id.deid offsets and id-phi.phrase types.

id.res, which the frozen protocol named as gold, is the deid tool's output (recall 0.967 and precision
0.749 against id.deid, the figures the tool's 2008 evaluation reports). From Amendment 2 on, gold PHI is
id.deid (offsets) with categories from id-phi.phrase (PHI_Type), both from the open-access deid 1.1
package. Nothing here prints or returns text outside the caller's process.
"""

from __future__ import annotations

import re
from collections import defaultdict
from difflib import SequenceMatcher
from dataclasses import dataclass
from pathlib import Path

from external_data import _REC, _TAG, tag_label

GOLD_SHIFT = 1           # id.deid offsets + 1 = note-text offsets (end exclusive); fitted on word boundaries: 98.8%

# Class of each gold PHI type (fixed in Amendment 2 before any corrected metric was computed).
#   patient: identifiers of the patient or the patient's relatives (HIPAA Safe Harbor), plus "Other" (conservative)
#   clinician: health-care provider names; facility: Location spans that overlap a Hospital or Wardname tag
#   year: year-only dates (not a Safe Harbor identifier); counted in the all-PHI analysis only
PATIENT_TYPES = {"PTName", "PTNameInitial", "RelativeProxyName", "Date", "Phone", "Age", "Other"}
GROUP = {"PTName": "name", "PTNameInitial": "name", "RelativeProxyName": "name", "HCPName": "name",
         "Date": "date", "DateYear": "date"}                    # everything else: "other"
FACILITY_TAGS = {"Hospital", "Wardname"}
ANALYSES = {"primary": {"patient"}, "secondary": {"patient", "clinician", "facility", "year"}}


@dataclass(frozen=True)
class GoldSpan:
    start: int
    end: int
    ptype: str
    cls: str
    group: str
    value: str


def load_res_offsets(folder: str | Path) -> dict[str, tuple[str, list[tuple[int, int, str]]]]:
    """{key: (note_text, [(start, end, tag_label)])}: id.res tags located in id.text, values stripped."""
    d = Path(folder).expanduser()
    text, res = (d / "id.text").read_text(errors="replace"), (d / "id.res").read_text(errors="replace")
    out = {}
    for (p1, n1, bt), (p2, n2, br) in zip(_REC.findall(text), _REC.findall(res)):
        if (p1, n1) != (p2, n2):
            raise ValueError("record keys out of order")
        parts = _TAG.split(br)
        literals, tags = parts[0::2], parts[1::2]
        m = re.fullmatch("(.+?)".join(re.escape(x) for x in literals), bt, re.S)
        if not m:
            raise ValueError("record does not align")
        spans = []
        for i, t in enumerate(tags, 1):
            s, e = m.span(i)
            v = bt[s:e]
            spans.append((s + len(v) - len(v.lstrip()), e - (len(v) - len(v.rstrip())), tag_label(t)))
        out[f"{p1}|{n1}"] = (bt, spans)
    return out


def norm_key(key: str) -> str:
    return "|".join(x.strip() for x in key.split("|"))


def load_deid(path: str | Path) -> dict[str, list[tuple[int, int]]]:
    out, key = {}, None
    for line in Path(path).expanduser().read_text(errors="replace").splitlines():
        h = re.fullmatch(r"\s*Patient\s+(\d+)\s+Note\s+(\d+)\s*", line)
        if h:
            key = f"{h.group(1)}|{h.group(2)}"
            out.setdefault(key, [])
            continue
        n = re.fullmatch(r"\s*(\d+)\s+(\d+)\s+(\d+)\s*", line)
        if n and key:
            out[key].append((int(n.group(2)), int(n.group(3))))
        elif line.strip():
            raise ValueError("unexpected line in id.deid")
    return out


def load_phrase_types(path: str | Path) -> dict[tuple[str, int, int], str]:
    """{(key, start, end): PHI_Type} from id-phi.phrase lines "patient note start end type term..."."""
    out = {}
    for line in Path(path).expanduser().read_text(errors="replace").splitlines():
        f = line.split(None, 5)
        if len(f) >= 5 and f[0].isdigit() and f[1].isdigit() and f[2].isdigit() and f[3].isdigit():
            out[(f"{f[0]}|{f[1]}", int(f[2]), int(f[3]))] = f[4]
        elif line.strip():
            raise ValueError("unexpected line in id-phi.phrase")
    return out


def classify(ptype: str, start: int, end: int, tags: list[tuple[int, int, str]]) -> str:
    if ptype in PATIENT_TYPES:
        return "patient"
    if ptype == "HCPName":
        return "clinician"
    if ptype == "DateYear":
        return "year"
    if ptype == "Location":
        return "facility" if any(s < end and start < e and lab in FACILITY_TAGS for s, e, lab in tags) else "patient"
    return "patient"                                    # unknown type: conservative, as the protocol's rule


def gold_for_notes(res: dict, deid: dict, types: dict) -> tuple[dict[str, list[GoldSpan]], dict]:
    """Gold spans per note key (keys as in external_data.Note.key, normalised). Returns (gold, stats)."""
    gold, stats = {}, {"untyped_spans": 0, "missing_records": []}
    for raw_key, (text, tags) in res.items():
        k = norm_key(raw_key)
        if k not in deid:
            stats["missing_records"].append(k)
            continue
        spans = []
        for s0, e0 in deid[k]:
            ptype = types.get((k, s0, e0))
            if ptype is None:
                stats["untyped_spans"] += 1
                ptype = "Other"
            s, e = s0 + GOLD_SHIFT, e0 + GOLD_SHIFT
            spans.append(GoldSpan(s, e, ptype, classify(ptype, s, e, tags), GROUP.get(ptype, "other"),
                                  text[s:e].strip()))
        gold[k] = spans
    return gold, stats


def note_status(spans: list[tuple[str, str, bool]], classes: set[str]) -> str:
    """spans: (cls, group, survived) -> leak / redacted / no_phi for the analysed classes."""
    sp = [x for x in spans if x[0] in classes]
    return "no_phi" if not sp else "leak" if any(x[2] for x in sp) else "redacted"


def leak_groups(spans: list[tuple[str, str, bool]], classes: set[str]) -> str:
    """For a leak note: which kinds of PHI survived ("name", "date_only", "other_only", "date_other")."""
    g = {x[1] for x in spans if x[0] in classes and x[2]}
    if "name" in g:
        return "name"
    if g == {"date"}:
        return "date_only"
    if g == {"other"}:
        return "other_only"
    return "date_other"


def normalise_masks(original: str, masked: str, marker: str = "<REDACTED>") -> str:
    """Replace each run of positions that Philter masked (now "*", not "*" before) by one marker."""
    out, i, n = [], 0, min(len(original), len(masked))
    while i < n:
        if masked[i] == "*" and original[i] != "*":
            j = i
            while j < n and masked[j] == "*" and original[j] != "*":
                j += 1
            out.append(marker)
            i = j
        else:
            out.append(masked[i])
            i += 1
    out.append(masked[n:])
    return "".join(out)


_PLACEHOLDER = re.compile(r"<[A-Z_]+>")
_GUARD = "\ue000"          # private-use character: cannot occur in the notes


def retained_positions(original: str, output: str) -> set[int]:
    """Indices of `original` whose character is kept, in place, in `output`.

    Same length (Philter masks character by character): compare position by position.
    Otherwise (Presidio): replace each <ENTITY> placeholder by one guard character first, so that letters
    inside a placeholder cannot be aligned to a gold token in an all-capitals note, then align."""
    if len(original) == len(output):
        return {i for i, (a, b) in enumerate(zip(original, output)) if a == b}
    guarded = _PLACEHOLDER.sub(_GUARD, output)
    keep = set()
    for a, b, n in SequenceMatcher(None, original, guarded, autojunk=False).get_matching_blocks():
        keep.update(range(a, a + n))
    return keep


def survives_at(start: int, end: int, original: str, keep: set[int]) -> bool:
    """Amendment 3 positional rule: the identifier is still readable at its own position, i.e. every
    alphanumeric character of the span is kept, or some whole token of two or more alphanumeric
    characters is kept."""
    idx = [i for i in range(start, end) if original[i].isalnum()]
    if not idx:
        return False
    if all(i in keep for i in idx):
        return True
    for m in re.finditer(r"[A-Za-z0-9]{2,}", original[start:end]):
        if all(start + i in keep for i in range(m.start(), m.end())):
            return True
    return False
