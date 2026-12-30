"""Labels-only check: do the tags in id.res agree with the official gold PHI locations in id.deid?

    .venv/bin/python3.15 experiments/chain/compare_gold.py \
        --data ~/physionet/physionet.org/files/deidentifiedmedicaltext/1.0 \
        --deid ~/physionet/deid-1.1/id.deid

id.deid (open-access deid 1.1 package) lists gold PHI character offsets per note ("Patient P  Note N"
headers, then "start  start  end" lines). id.res is the corpus with PHI replaced by tags; the tag labels
look like the deid tool's own detection categories, so it may be tool output rather than gold.
Uses no verifier or de-identifier output. Prints aggregate counts and tag category labels only;
never prints note text or span values.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from external_data import _REC, _TAG, sample_notes, load_physionet, tag_label  # noqa: E402

SHIFTS = range(-3, 4)


def res_spans(folder: Path) -> dict[str, tuple[str, list[tuple[int, int, str]]]]:
    """{key: (note_text, [(start, end, label)])} with offsets into the note text, values stripped."""
    text = (folder / "id.text").read_text(errors="replace")
    res = (folder / "id.res").read_text(errors="replace")
    out = {}
    for (p1, n1, bt), (p2, n2, br) in zip(_REC.findall(text), _REC.findall(res)):
        assert (p1, n1) == (p2, n2)
        parts = _TAG.split(br)
        literals, tags = parts[0::2], parts[1::2]
        m = re.fullmatch("(.+?)".join(re.escape(x) for x in literals), bt, re.S)
        assert m, "record does not align"
        spans = []
        for i, t in enumerate(tags, 1):
            s, e = m.span(i)
            v = bt[s:e]
            s += len(v) - len(v.lstrip())
            e -= len(v) - len(v.rstrip())
            spans.append((s, e, tag_label(t)))
        out[f"{p1.strip()}|{n1.strip()}"] = (bt, spans)
    return out


def gold_spans(path: Path) -> dict[str, list[tuple[int, int]]]:
    out, key = defaultdict(list), None
    for line in path.read_text(errors="replace").splitlines():
        h = re.fullmatch(r"\s*Patient\s+(\d+)\s+Note\s+(\d+)\s*", line)
        if h:
            key = f"{h.group(1)}|{h.group(2)}"
            out.setdefault(key, [])
            continue
        n = re.fullmatch(r"\s*(\d+)\s+(\d+)\s+(\d+)\s*", line)
        if n and key:
            out[key].append((int(n.group(2)), int(n.group(3))))
        elif line.strip():
            raise ValueError("unexpected line format in id.deid")
    return dict(out)


def boundary_rate(notes, gold, shift, incl) -> float:
    ok = tot = 0
    for k, (t, _) in notes.items():
        for s, e in gold.get(k, []):
            s2, e2 = s + shift, e + shift + (1 if incl else 0)
            if not (0 <= s2 < e2 <= len(t)):
                continue
            tot += 1
            left = s2 == 0 or not t[s2 - 1].isalnum()
            right = e2 == len(t) or not t[e2].isalnum()
            ok += int(left and right and t[s2].isalnum() and t[e2 - 1].isalnum())
    return ok / tot if tot else 0.0


def shape(v: str) -> str:
    d, a = any(c.isdigit() for c in v), any(c.isalpha() for c in v)
    return "digits" if d and not a else "letters" if a and not d else "mixed" if d and a else "other"


def compare(notes, gold, shift, incl, keys=None) -> dict:
    keys = keys if keys is not None else list(notes)
    res_lab, res_hit = Counter(), Counter()
    g_tot = g_hit = g_exact = 0
    gold_only_shape, gold_only_short = Counter(), 0
    for k in keys:
        t, rs = notes[k]
        gs = [(s + shift, e + shift + (1 if incl else 0)) for s, e in gold.get(k, [])]
        for s, e, lab in rs:
            res_lab[lab] += 1
            res_hit[lab] += int(any(s < ge and gs_ < e for gs_, ge in gs))
        for gs_, ge in gs:
            g_tot += 1
            hit = any(gs_ < e and s < ge for s, e, _ in rs)
            g_hit += int(hit)
            g_exact += int(any(gs_ == s and ge == e for s, e, _ in rs))
            if not hit:
                v = t[max(gs_, 0):max(ge, 0)].strip()
                gold_only_shape[shape(v)] += 1
                gold_only_short += int(len(v) <= 1)
    n_res = sum(res_lab.values())
    return {"notes": len(keys), "gold_spans": g_tot, "res_spans": n_res,
            "gold_overlapped_by_res": g_hit, "gold_exact_res": g_exact,
            "res_overlapping_gold": sum(res_hit.values()),
            "res_without_gold_by_label": {l: res_lab[l] - res_hit[l] for l in sorted(res_lab) if res_lab[l] - res_hit[l]},
            "res_by_label": {l: {"spans": res_lab[l], "overlap_gold": res_hit[l]} for l in sorted(res_lab)},
            "gold_only_by_shape": dict(gold_only_shape), "gold_only_single_char": gold_only_short}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--deid", required=True)
    a = ap.parse_args()
    notes = res_spans(Path(a.data).expanduser())
    gold = gold_spans(Path(a.deid).expanduser())
    missing = sorted(set(notes) ^ set(gold))
    conv = {f"shift{s}_{'incl' if inc else 'excl'}": boundary_rate(notes, gold, s, inc)
            for s in SHIFTS for inc in (False, True)}
    best = max(conv, key=conv.get)
    s, inc = int(best.split("_")[0][5:]), best.endswith("incl")
    sample_keys = [n.key.replace(" ", "") for n in sample_notes(load_physionet(a.data))]
    print(json.dumps({
        "records": {"id_text": len(notes), "id_deid": len(gold), "keys_only_in_one": len(missing)},
        "offset_convention": {"chosen": best, "token_boundary_rate": {k: round(v, 3) for k, v in conv.items()}},
        "corpus": compare(notes, gold, s, inc),
        "sample": compare(notes, gold, s, inc, [k for k in sample_keys if k in notes]),
    }, indent=1))


if __name__ == "__main__":
    main()
