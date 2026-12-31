"""Amendment 2: the PhysioNet check against the official gold standard (id.deid), from the night-1 caches.

No model is called: every Presidio and LLM response is replayed from ~/physionet-work (a missing record
stops the run). Prints and writes aggregate counts, rates and PHI type names only.

    PY=.venv/bin/python3.15; D=~/physionet/physionet.org/files/deidentifiedmedicaltext/1.0; G=~/physionet/deid-1.1
    $PY experiments/chain/run_correction.py check     --data $D --gold $G
    $PY experiments/chain/run_correction.py classes   --data $D --gold $G --work ~/physionet-work
    $PY experiments/chain/run_correction.py recompute --data $D --gold $G --work ~/physionet-work

check      gold files: types, untyped spans, records missing from id.deid (no caches)
classes    note classes (leak / redacted / no_phi) under id.res and under id.deid, from Presidio outputs only
recompute  as-specified metrics reproduced (must equal the committed aggregate), corrected metrics,
           and the Part A exploratory analyses
positional Amendment 3 sensitivity: survival judged at the span's own position (and the combined rule)
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_external as rx                                                    # noqa: E402
from external_data import load_physionet, sample_notes                       # noqa: E402
from gold_data import (ANALYSES, gold_for_notes, leak_groups, load_deid,     # noqa: E402
                       load_phrase_types, load_res_offsets, norm_key, note_status, retained_positions, survives_at)
from src.pager_chain.live import JsonlCache, LivePresidio, OllamaClient      # noqa: E402

VERIFIERS = ["presidio_self", "gemma_gate", "gemma_aware", "qwen_aware"]
TAU = "0.2"
MIN_N = 30          # Amendment 3: fewer leak (or redacted) notes than this -> the criterion is reported as inconclusive


def gold_metrics(rows: list[dict], verifiers: list[str]) -> dict:
    """rows: {spans: [(cls, group, survived)], scores: {v: (score, ok)}}. Adds separation and end-to-end leak."""
    out = {}
    for analysis, classes in ANALYSES.items():
        strata = [note_status(r["spans"], classes) for r in rows]
        a = {"notes": dict(Counter(strata)), "verifiers": {}}
        for v in verifiers:
            a["verifiers"][v] = {}
            for tau in rx.THRESHOLDS:
                blocked = [r["scores"][v][0] >= tau for r in rows]

                def count(st, want):
                    idx = [i for i, s in enumerate(strata) if s == st]
                    return sum(blocked[i] == want for i in idx), len(idx)
                lb, rr, nr = count("leak", True), count("redacted", False), count("no_phi", False)
                released_leak = lb[1] - lb[0]
                m = {"leak_blocked": rx.rate(*lb), "redacted_released": rx.rate(*rr), "no_phi_released": rx.rate(*nr),
                     "parse_failures": sum(not r["scores"][v][1] for r in rows)}
                m["working"] = bool(lb[1] and rr[1] and lb[0] / lb[1] >= 0.95 and rr[0] / rr[1] >= 0.50)
                m["inconclusive"] = lb[1] < MIN_N or rr[1] < MIN_N
                m["separation"] = (round(lb[0] / lb[1] - (1 - rr[0] / rr[1]), 4) if lb[1] and rr[1] else None)
                m["end_to_end_leak"] = rx.rate(released_leak, lb[1] + rr[1])
                a["verifiers"][v][str(tau)] = m
        out[analysis] = a
    return out


def load_all(args):
    notes = load_physionet(args.data)
    sample = sample_notes(notes)
    res = load_res_offsets(args.data)
    g = Path(args.gold).expanduser()
    deid, types = load_deid(g / "id.deid"), load_phrase_types(g / "id-phi.phrase")
    gold, stats = gold_for_notes(res, deid, types)
    return notes, sample, res, deid, types, gold, stats


def cmd_check(args) -> None:
    notes, sample, res, deid, types, gold, stats = load_all(args)
    deid_spans = {(k, s, e) for k, v in deid.items() for s, e in v}
    sample_keys = {norm_key(n.key) for n in sample}
    tagged = {norm_key(n.key) for n in notes if n.spans}
    miss = stats["missing_records"]
    print(json.dumps({
        "id_deid_spans": len(deid_spans), "id_phi_phrase_spans": len(types),
        "phrase_spans_matching_deid": len(deid_spans & set(types)),
        "untyped_deid_spans": stats["untyped_spans"],
        "gold_types": dict(Counter(types[x] for x in deid_spans if x in types)),
        "gold_classes": dict(Counter(s.cls for v in gold.values() for s in v)),
        "missing_records": {"count": len(miss), "in_sample": len(set(miss) & sample_keys),
                            "in_sample_with_tags": len(set(miss) & sample_keys & tagged)},
    }, indent=1))


def replay(args):
    work = rx.check_outside_repo(Path(args.work))
    pres = LivePresidio(JsonlCache(work / "presidio.jsonl", mode="replay"))
    caches = {n: JsonlCache(work / f"{n}.jsonl", mode="replay") for n in VERIFIERS[1:]}
    client = OllamaClient()                     # never called: replay caches raise on a missing record
    dets = {"gemma_gate": rx.llm("gemma", rx.GATE_PROMPT, caches["gemma_gate"], client, "gemma_gate"),
            "gemma_aware": rx.llm("gemma", rx.AWARE_PROMPT, caches["gemma_aware"], client, "gemma_aware"),
            "qwen_aware": rx.llm("qwen", rx.AWARE_PROMPT, caches["qwen_aware"], client, "qwen_aware")}
    return work, pres, dets


def spans_res(note, output) -> tuple[list, int]:
    out, excl = [], 0
    for s in note.spans:
        if len(s.value) <= 1:
            excl += 1
            continue
        out.append((s.cls, s.label, rx.survives(s.value, output)))
    return out, excl


def spans_gold(gspans, output) -> tuple[list, int]:
    out, excl = [], 0
    for s in gspans:
        if len(s.value) <= 1:
            excl += 1
            continue
        out.append((s.cls, s.group, rx.survives(s.value, output)))
    return out, excl


def spans_gold_positional(gspans, original, output) -> list:
    keep = retained_positions(original, output)
    return [(s.cls, s.group, survives_at(s.start, s.end, original, keep)) for s in gspans if len(s.value) > 1]


def value_only_leaks(rows_value: list, rows_pos: list) -> dict:
    """Notes that are leaks under the frozen value rule but not under the positional rule, per analysis."""
    return {a: sum(note_status(v["spans"], c) == "leak" and note_status(q["spans"], c) != "leak"
                   for v, q in zip(rows_value, rows_pos)) for a, c in ANALYSES.items()}


def with_union(sc: dict) -> dict:
    sc = dict(sc)
    sc["aware_union"] = (max(sc["gemma_aware"][0], sc["qwen_aware"][0]), sc["gemma_aware"][1] and sc["qwen_aware"][1])
    return sc


def cmd_classes(args) -> None:
    notes, sample, res, deid, types, gold, stats = load_all(args)
    work, pres, _ = replay(args)
    table, residual = {}, {}
    used = [n for n in sample if norm_key(n.key) in gold]
    for analysis, classes in ANALYSES.items():
        old_classes = {"primary": {"patient"}, "secondary": {"patient", "clinician", "facility"}}[analysis]
        t = Counter()
        for n in used:
            o = pres.deidentify(n.text)
            old = note_status(spans_res(n, o)[0], old_classes)
            new = note_status(spans_gold(gold[norm_key(n.key)], o)[0], classes)
            t[f"{old}->{new}"] += 1
        table[analysis] = dict(sorted(t.items()))
    by_type = Counter()
    surv_type = Counter()
    for n in used:
        o = pres.deidentify(n.text)
        for s in gold[norm_key(n.key)]:
            if len(s.value) > 1:
                by_type[s.ptype] += 1
                surv_type[s.ptype] += int(rx.survives(s.value, o))
    residual = {t: {"spans": by_type[t], "survived": surv_type[t]} for t in sorted(by_type)}
    rx.write("correction_classes.json", {
        "protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 2)",
        "notes_used": len(used), "excluded_missing_from_id_deid": len(sample) - len(used),
        "old_to_new_note_class": table, "presidio_residual_by_gold_type": residual})


def cmd_recompute(args) -> None:
    notes, sample, res, deid, types, gold, stats = load_all(args)
    work, pres, dets = replay(args)

    def scores(o):
        sc = {"presidio_self": (pres.score(o).score, True)}
        for name, d in dets.items():
            det = d.score(o)
            sc[name] = (det.score, det.ok)
        return sc

    # 1. as specified (id.res), all 1,166 notes: must reproduce the committed aggregate
    rows_old = []
    for n in sample:
        o = pres.deidentify(n.text)
        rows_old.append({"spans": spans_res(n, o)[0], "scores": scores(o)})
    old = rx.physionet_metrics(rows_old, VERIFIERS)
    committed = json.loads((rx.RESULTS / "physionet_aggregate.json").read_text())["metrics"]
    if json.loads(json.dumps(old)) != committed:
        sys.exit("STOP: replay does not reproduce the committed as-specified metrics")
    print("as-specified metrics reproduced from the caches", flush=True)

    # 2. corrected (id.deid), notes present in id.deid
    used = [n for n in sample if norm_key(n.key) in gold]
    rows, excl = [], 0
    for n in used:
        o = pres.deidentify(n.text)
        sp, e = spans_gold(gold[norm_key(n.key)], o)
        excl += e
        rows.append({"spans": sp, "scores": scores(o)})
    corrected = gold_metrics(rows, VERIFIERS)

    # 3. Part A (exploratory, corrected labels only)
    part_a = {}
    for analysis, classes in ANALYSES.items():
        strata = [note_status(r["spans"], classes) for r in rows]
        leak_idx = [i for i, s in enumerate(strata) if s == "leak"]
        red_idx = [i for i, s in enumerate(strata) if s == "redacted"]
        blocked = {v: [rows[i]["scores"][v][0] >= float(TAU) for i in range(len(rows))] for v in VERIFIERS}
        g, q = blocked["gemma_aware"], blocked["qwen_aware"]
        overlap = Counter(("both_released" if not g[i] and not q[i] else "both_blocked" if g[i] and q[i]
                           else "only_gemma_released" if not g[i] else "only_qwen_released") for i in leak_idx)
        groups = Counter(leak_groups(rows[i]["spans"], classes) for i in leak_idx)
        by_group = {}
        for grp in sorted(groups):
            idx = [i for i in leak_idx if leak_groups(rows[i]["spans"], classes) == grp]
            by_group[grp] = {v: rx.rate(sum(blocked[v][i] for i in idx), len(idx)) for v in VERIFIERS}
        combos = {}
        for r_ in range(2, len(VERIFIERS) + 1):
            for combo in itertools.combinations(VERIFIERS, r_):
                any_b = [any(blocked[v][i] for v in combo) for i in range(len(rows))]
                lb = sum(any_b[i] for i in leak_idx)
                rr = sum(not any_b[i] for i in red_idx)
                combos["+".join(combo)] = {"leak_blocked": rx.rate(lb, len(leak_idx)),
                                           "redacted_released": rx.rate(rr, len(red_idx)),
                                           "working": bool(leak_idx and red_idx and lb / len(leak_idx) >= 0.95
                                                           and rr / len(red_idx) >= 0.50)}
        part_a[analysis] = {"tau": float(TAU), "aware_miss_overlap_on_leak_notes": dict(overlap),
                            "leak_notes_by_surviving_kind": dict(groups),
                            "leak_blocked_by_surviving_kind": by_group,
                            "block_if_any_flags": combos}

    rx.write("physionet_corrected_aggregate.json", {
        "protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 2)",
        "gold": "id.deid offsets + id-phi.phrase types (deid 1.1)",
        "sample": {"notes_specified": len(sample), "notes_used": len(used),
                   "excluded_missing_from_id_deid": len(sample) - len(used),
                   "excluded_single_char_gold_spans": excl, "untyped_gold_spans": stats["untyped_spans"]},
        "as_specified_metrics_reproduced": True,
        "corrected_metrics": corrected,
        "part_a_exploratory": part_a})


def cmd_positional(args) -> None:
    """Amendment 3 sensitivity on night 1: corrected gold, survival judged at the span's own position."""
    notes, sample, res, deid, types, gold, stats = load_all(args)
    work, pres, dets = replay(args)
    used = [n for n in sample if norm_key(n.key) in gold]
    rows_v, rows_p = [], []
    for n in used:
        o = pres.deidentify(n.text)
        sc = {"presidio_self": (pres.score(o).score, True)}
        for name, d in dets.items():
            det = d.score(o)
            sc[name] = (det.score, det.ok)
        sc = with_union(sc)
        g = gold[norm_key(n.key)]
        rows_v.append({"spans": spans_gold(g, o)[0], "scores": sc})
        rows_p.append({"spans": spans_gold_positional(g, n.text, o), "scores": sc})
    v = VERIFIERS + ["aware_union"]
    rx.write("physionet_positional_aggregate.json", {
        "protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 3, positional sensitivity)",
        "notes_used": len(used),
        "leak_notes_by_value_only": value_only_leaks(rows_v, rows_p),
        "value_rule_metrics": gold_metrics(rows_v, v),
        "positional_rule_metrics": gold_metrics(rows_p, v)})


def main() -> None:
    logging.disable(logging.CRITICAL)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("check", cmd_check), ("classes", cmd_classes), ("recompute", cmd_recompute),
                     ("positional", cmd_positional)):
        s = sub.add_parser(name)
        s.add_argument("--data", required=True)
        s.add_argument("--gold", required=True, help="folder with id.deid and id-phi.phrase")
        if name != "check":
            s.add_argument("--work", required=True)
        s.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
