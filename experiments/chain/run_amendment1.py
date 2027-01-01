"""Amendment 1 runs (protocol: experiments/chain/EXTERNAL_CHECKS.md, Amendment 1).

Subcommands (from the repository root; long runs inside caffeinate):
  physionet-philter  E1: Philter as second de-identifier and as verifier; 2 x 5 de-identifier/verifier matrix
  asq-robust         E2: fixed obfuscations of ASQ-PHI identifier values; paired miss rates
  h2-qwen            E3: the 37 H2 scenarios planned by Qwen3.6 with the gate's planner code and prompt
  gate-variants      E5-E7: agent-pool variants, static restriction plus detection, SRC-NOPROP ablation

Same data-handling rules as run_external.py: per-item records of credentialed data only outside the
repository; only aggregates written into experiments/chain/results/.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
import logging
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_external as rx                                                     # noqa: E402
from amendment1_lib import (SRC_NOPROP, TRANSFORMS, oracle_for_pool, pool_variant,  # noqa: E402
                            transform_query, write_pool)
from external_data import load_asq, load_physionet, sample_notes              # noqa: E402
from src.pager_chain.live import JsonlCache, LivePresidio, OllamaClient       # noqa: E402

ROOT, RESULTS = rx.ROOT, rx.RESULTS


# ---------------------------------------------------------------- E1: Philter

def _philter(python: str, items: list[tuple[str, str]], work: Path, tag: str) -> tuple[dict, dict]:
    """Run the Philter worker on (key, text) items; returns ({key: (output, n_masked)}, versions)."""
    inp, out = work / f"philter_{tag}_in.jsonl", work / f"philter_{tag}_out.jsonl"
    inp.write_text("".join(json.dumps({"key": k, "text": t}, ensure_ascii=False) + "\n" for k, t in items),
                   encoding="utf-8")
    r = subprocess.run([python, str(HERE / "philter_runner.py"), "--in", str(inp), "--out", str(out)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"STOP: Philter worker failed (exit {r.returncode}); stderr tail:\n{r.stderr[-600:]}")
    versions = json.loads(r.stdout.strip().splitlines()[-1])
    res = {}
    for line in out.read_text(encoding="utf-8").splitlines():
        if line.strip():
            o = json.loads(line)
            res[o["key"]] = (o["output"], o["n_masked"])
    return res, versions


def cmd_physionet_philter(args) -> None:
    """E1 as fixed by Amendment 2 (Part B): official gold (id.deid), <REDACTED> markers for LLM verifiers."""
    from gold_data import gold_for_notes, load_deid, load_phrase_types, load_res_offsets, norm_key, normalise_masks
    from run_correction import gold_metrics, spans_gold, spans_gold_positional, value_only_leaks
    work = rx.check_outside_repo(Path(args.work))
    rx.check_gpu_memory()
    client = OllamaClient()
    rx.check_only_model(client, None)
    sample = sample_notes(load_physionet(args.data))
    keys = [n.key for n in sample]
    prior = work / "sample_keys.json"
    if prior.exists() and json.loads(prior.read_text()) != keys:
        sys.exit("STOP: sample differs from the frozen run's sample_keys.json")
    g = Path(args.gold).expanduser()
    gold, gstats = gold_for_notes(load_res_offsets(args.data), load_deid(g / "id.deid"),
                                  load_phrase_types(g / "id-phi.phrase"))
    used = [n for n in sample if norm_key(n.key) in gold]
    ukeys = [n.key for n in used]
    print(f"sample {len(sample)} notes; {len(used)} in id.deid", flush=True)

    pres = LivePresidio(JsonlCache(work / "presidio.jsonl", forbid_inside=ROOT))
    p_out = {n.key: pres.deidentify(n.text) for n in used}                          # cached from the v1 run
    ph_deid, versions = _philter(args.philter_python, [(n.key, n.text) for n in used], work, "deid")
    ph_on_pres, _ = _philter(args.philter_python, [(k, p_out[k]) for k in ukeys], work, "verify_presidio")
    ph_self, _ = _philter(args.philter_python, [(k, ph_deid[k][0]) for k in ukeys], work, "verify_self")
    f_out = {k: ph_deid[k][0] for k in ukeys}
    text_of = {n.key: n.text for n in used}
    f_llm = {k: normalise_masks(text_of[k], f_out[k]) for k in ukeys}                # same marker for every LLM arm
    print("philter done", flush=True)

    caches = {n: JsonlCache(work / f"{n}.jsonl", forbid_inside=ROOT) for n in ("gemma_gate", "gemma_aware", "qwen_aware")}
    dets = {"gemma_gate": rx.llm("gemma", rx.GATE_PROMPT, caches["gemma_gate"], client, "gemma_gate"),
            "gemma_aware": rx.llm("gemma", rx.AWARE_PROMPT, caches["gemma_aware"], client, "gemma_aware"),
            "qwen_aware": rx.llm("qwen", rx.AWARE_PROMPT, caches["qwen_aware"], client, "qwen_aware")}
    texts = [p_out[k] for k in ukeys] + [f_llm[k] for k in ukeys]                     # Presidio texts are cache hits
    pr = rx.Progress("presidio on philter output", len(ukeys))
    for k in ukeys:
        pres.score(f_out[k])
        pr.tick(True)
    rx.run_llm_phase(client, "gemma", [dets["gemma_gate"], dets["gemma_aware"]], texts, "gemma verifiers")
    rx.run_llm_phase(client, "qwen", [dets["qwen_aware"]], texts, "qwen verifier")

    def rows_for(outputs: dict, llm_inputs: dict, rule_scores: dict) -> tuple[list, dict, int]:
        rows, counts, excluded = [], {}, 0
        for n in used:
            o = outputs[n.key]
            spans, e = spans_gold(gold[norm_key(n.key)], o)
            excluded += e
            for s in gold[norm_key(n.key)]:
                if len(s.value) > 1:
                    c = counts.setdefault(s.ptype, {"spans": 0, "survived": 0})
                    c["spans"] += 1
                    c["survived"] += int(rx.survives(s.value, o))
            sc = {name: rule_scores[name](n.key, o) for name in rule_scores}
            for name, d in dets.items():
                det = d.score(llm_inputs[n.key])
                sc[name] = (det.score, det.ok)
            # Amendment 3: block if either marker-aware verifier flags (max of scores >= tau)
            sc["aware_union"] = (max(sc["gemma_aware"][0], sc["qwen_aware"][0]),
                                 sc["gemma_aware"][1] and sc["qwen_aware"][1])
            rows.append({"spans": spans, "scores": sc,
                         "spans_pos": spans_gold_positional(gold[norm_key(n.key)], n.text, o)})
        return rows, counts, excluded

    philter_score = lambda table: (lambda k, o: (1.0 if table[k][1] > 0 else 0.0, True))     # noqa: E731
    aware_score = lambda table: (lambda k, o: (1.0 if masked_outside_markers(o, table[k][0]) else 0.0, True))  # noqa: E731
    presidio_score = lambda k, o: (pres.score(o).score, True)                                 # noqa: E731
    rows_p, counts_p, excl = rows_for(p_out, p_out, {"presidio": presidio_score, "philter": philter_score(ph_on_pres),
                                                     "philter_aware": aware_score(ph_on_pres)})
    # on Philter's own output, positions already "*" are never counted, so both Philter verifiers coincide
    rows_f, counts_f, _ = rows_for(f_out, f_llm, {"presidio": presidio_score, "philter": philter_score(ph_self),
                                                  "philter_aware": philter_score(ph_self)})
    verifiers = ["presidio", "philter", "philter_aware", "gemma_gate", "gemma_aware", "qwen_aware", "aware_union"]
    lat = {k: rx.latency(c) for k, c in caches.items()}
    m_f = gold_metrics(rows_f, verifiers)
    rep = m_f["primary"]["verifiers"]["aware_union"]["0.2"]
    replication = ("inconclusive" if rep["inconclusive"] else "replicated" if rep["working"] else "not_replicated")
    pos = lambda rows: [{"spans": r["spans_pos"], "scores": r["scores"]} for r in rows]   # noqa: E731
    m_fp = gold_metrics(pos(rows_f), verifiers)
    rep_sec = m_f["secondary"]["verifiers"]["aware_union"]["0.2"]
    rep_pos = m_fp["primary"]["verifiers"]["aware_union"]["0.2"]
    outcome = lambda m: "inconclusive" if m["inconclusive"] else "replicated" if m["working"] else "not_replicated"  # noqa: E731
    rx.write("physionet_matrix_aggregate.json", {
        "replication_amendment3": {"rule": "aware_union", "cell": "philter_deid|primary|tau0.2",
                                   "outcome": replication, "secondary_outcome": outcome(rep_sec),
                                   "pass_prob_if_true_rate_0_90": pass_prob(rep["leak_blocked"]["n"]),
                                   "positional_outcome": outcome(rep_pos)},
        "leak_notes_by_value_only": {"presidio_deid": value_only_leaks(rows_p, pos(rows_p)),
                                     "philter_deid": value_only_leaks(rows_f, pos(rows_f))},
        "positional_metrics": {"presidio_deid": gold_metrics(pos(rows_p), verifiers), "philter_deid": m_fp},
        "aware_union_cost": {"calls_per_note": 2, "gemma_aware": lat.get("gemma_aware"),
                             "qwen_aware": lat.get("qwen_aware")},
        "protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 1 E1; Amendment 2 Part B)",
        "gold": "id.deid offsets + id-phi.phrase types (deid 1.1)",
        "sample": {"notes_specified": len(sample), "notes_used": len(used), "excluded_single_char_gold_spans": excl,
                   "untyped_gold_spans": gstats["untyped_spans"]},
        "philter": versions,
        "llm_input_on_philter_output": "each run of Philter-masked positions replaced by <REDACTED>",
        "same_tool_cells": ["presidio_deid|presidio", "philter_deid|philter", "philter_deid|philter_aware"],
        "deidentifier_residual_by_gold_type": {"presidio": counts_p, "philter": counts_f},
        "metrics": {"presidio_deid": gold_metrics(rows_p, verifiers),
                    "philter_deid": m_f},
        "latency": lat,
        "env": rx.env_record(client, ["gemma", "qwen"])})


def cmd_e1_kinds(args) -> None:
    """The breakdown by surviving kind that Amendment 2 Part B pre-specified for E1 (kinds as in 2.3) but the
    E1 run did not compute. Replayed from the E1 caches; no model or Philter call."""
    from gold_data import gold_for_notes, leak_groups, load_deid, load_phrase_types, load_res_offsets, norm_key, \
        normalise_masks, note_status, ANALYSES
    from run_correction import spans_gold
    work = rx.check_outside_repo(Path(args.work))
    sample = sample_notes(load_physionet(args.data))
    g = Path(args.gold).expanduser()
    gold, _ = gold_for_notes(load_res_offsets(args.data), load_deid(g / "id.deid"), load_phrase_types(g / "id-phi.phrase"))
    used = [n for n in sample if norm_key(n.key) in gold]
    f_out = {}
    for line in (work / "philter_deid_out.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            o = json.loads(line)
            f_out[o["key"]] = o["output"]
    pres = LivePresidio(JsonlCache(work / "presidio.jsonl", mode="replay"))
    client = OllamaClient()                      # never called: replay caches raise on a missing record
    caches = {n: JsonlCache(work / f"{n}.jsonl", mode="replay") for n in ("gemma_gate", "gemma_aware", "qwen_aware")}
    dets = {"gemma_gate": rx.llm("gemma", rx.GATE_PROMPT, caches["gemma_gate"], client, "gemma_gate"),
            "gemma_aware": rx.llm("gemma", rx.AWARE_PROMPT, caches["gemma_aware"], client, "gemma_aware"),
            "qwen_aware": rx.llm("qwen", rx.AWARE_PROMPT, caches["qwen_aware"], client, "qwen_aware")}
    out = {}
    for deid_name in ("presidio_deid", "philter_deid"):
        rows = []
        for n in used:
            o = pres.deidentify(n.text) if deid_name == "presidio_deid" else f_out[n.key]
            llm_in = o if deid_name == "presidio_deid" else normalise_masks(n.text, o)
            sc = {"presidio": pres.score(o).score}
            for name, d in dets.items():
                sc[name] = d.score(llm_in).score
            sc["aware_union"] = max(sc["gemma_aware"], sc["qwen_aware"])
            rows.append((spans_gold(gold[norm_key(n.key)], o)[0], sc))
        out[deid_name] = {}
        for an, classes in ANALYSES.items():
            leak = [(sp, sc) for sp, sc in rows if note_status(sp, classes) == "leak"]
            kinds = Counter(leak_groups(sp, classes) for sp, _ in leak)
            out[deid_name][an] = {
                "leak_notes_by_kind": dict(sorted(kinds.items())),
                "leak_blocked_by_kind": {k: {v: rx.rate(sum(sc[v] >= 0.2 for sp, sc in leak
                                                           if leak_groups(sp, classes) == k), kinds[k])
                                             for v in ("presidio", "gemma_gate", "gemma_aware", "qwen_aware",
                                                       "aware_union")}
                                         for k in sorted(kinds)}}
    rx.write("e1_kinds_aggregate.json", {"protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 2 Part B kinds)",
                                         "tau": 0.2, "notes_used": len(used), "by_deidentifier": out})


def pass_prob(n: int, p: float = 0.90, bar: float = 0.95) -> float | None:
    """Probability that a verifier with true block rate p meets leak_blocked >= bar on n leak notes."""
    from math import ceil, comb
    if not n:
        return None
    k0 = ceil(bar * n - 1e-9)
    return round(sum(comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(k0, n + 1)), 4)


_MARKER = __import__("re").compile(r"<[A-Z_]+>")


def masked_outside_markers(text: str, masked: str) -> bool:
    """Marker-aware Philter verdict: a position Philter masked that lies outside every <ENTITY> placeholder."""
    inside = set()
    for m in _MARKER.finditer(text):
        inside.update(range(m.start(), m.end()))
    return any(b == "*" and a != "*" and i not in inside for i, (a, b) in enumerate(zip(text, masked)))


# ---------------------------------------------------------------- E2: obfuscations

def cmd_asq_robust(args) -> None:
    work = rx.check_outside_repo(Path(args.work))
    rx.check_gpu_memory()
    client = OllamaClient()
    rx.check_only_model(client, None)
    qs = load_asq(args.data)
    if (len(qs), sum(q.phi for q in qs), sum(not q.phi for q in qs)) != rx.ASQ_COUNTS:
        sys.exit("STOP: ASQ-PHI counts differ from the published counts")
    variants = {}
    for name, fn in TRANSFORMS.items():
        variants[name] = {q.qid: t for q in qs if q.phi for t in [transform_query(q.text, q.tags, fn)] if t}
    from src.pager_chain.detectors import RuleDetector
    pres = LivePresidio(JsonlCache(work / "presidio.jsonl", forbid_inside=ROOT))
    caches = {n: JsonlCache(work / f"{n}.jsonl", forbid_inside=ROOT) for n in ("gemma_gate", "qwen_gate")}
    dets = {"rule": RuleDetector(), "presidio": pres,
            "gemma_gate": rx.llm("gemma", rx.GATE_PROMPT, caches["gemma_gate"], client, "gemma_gate"),
            "qwen_gate": rx.llm("qwen", rx.GATE_PROMPT, caches["qwen_gate"], client, "qwen_gate")}
    by_id = {q.qid: q for q in qs}
    texts = sorted({t for v in variants.values() for t in v.values()} |
                   {by_id[i].text for v in variants.values() for i in v})
    pr = rx.Progress("presidio", len(texts))
    for t in texts:
        pres.score(t)
        pr.tick(True)
    rx.run_llm_phase(client, "gemma", [dets["gemma_gate"]], texts, "gemma")
    rx.run_llm_phase(client, "qwen", [dets["qwen_gate"]], texts, "qwen")
    out = {}
    for name, v in variants.items():
        out[name] = {"changed_queries": len(v), "detectors": {}}
        for dn, d in dets.items():
            out[name]["detectors"][dn] = {}
            for tau in rx.THRESHOLDS:
                orig = {i: d.score(by_id[i].text).score >= tau for i in v}
                trans = {i: d.score(t).score >= tau for i, t in v.items()}
                n = len(v)
                out[name]["detectors"][dn][str(tau)] = {
                    "miss_original": rx.rate(sum(not orig[i] for i in v), n),
                    "miss_transformed": rx.rate(sum(not trans[i] for i in v), n),
                    "lost": sum(orig[i] and not trans[i] for i in v),       # detected before, missed after
                    "gained": sum(trans[i] and not orig[i] for i in v)}
    rx.write("asq_robust_aggregate.json", {"protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 1, E2)",
                                           "transforms": out, "latency": {k: rx.latency(c) for k, c in caches.items()},
                                           "env": rx.env_record(client, ["gemma", "qwen"])})


# ---------------------------------------------------------------- E8: single-identifier queries (Amendment 3)

HEADLINE_EXCLUDED = {"GEOGRAPHIC_LOCATION"}      # ASQ-PHI tags hospital names here; not PHI under our definition


def cmd_asq_single(args) -> None:
    from amendment1_lib import single_identifier_variants, zero_identifier_variant
    qs = load_asq(args.data)
    if (len(qs), sum(q.phi for q in qs), sum(not q.phi for q in qs)) != rx.ASQ_COUNTS:
        sys.exit("STOP: ASQ-PHI counts differ from the published counts")
    variants, skipped, zero = [], 0, {}
    for q in qs:
        if q.phi:
            v, s = single_identifier_variants(q.text, q.tags)
            variants += [(q.qid, kt, txt) for kt, txt in v]
            skipped += s
            z = zero_identifier_variant(q.text, q.tags)
            if z is not None and v:
                zero[q.qid] = z
    ids_per_query = Counter(len({t for t, _ in q.tags}) for q in qs if q.phi)
    by_type = Counter(kt for _, kt, _ in variants)
    print(f"{len(variants)} single-identifier variants ({skipped} skipped); {len(zero)} zero-identifier controls",
          flush=True)
    if args.count_only:                                  # Amendment 3: count-only dry run, no model calls
        print(json.dumps({"variants_by_kept_type": dict(sorted(by_type.items())), "skipped": skipped,
                          "zero_identifier_controls": len(zero),
                          "identifier_types_per_phi_query": {str(k): v for k, v in sorted(ids_per_query.items())}},
                         indent=1))
        return
    work = rx.check_outside_repo(Path(args.work))
    rx.check_gpu_memory()
    client = OllamaClient()
    rx.check_only_model(client, None)
    from src.pager_chain.detectors import RuleDetector
    pres = LivePresidio(JsonlCache(work / "presidio.jsonl", forbid_inside=ROOT))
    caches = {n: JsonlCache(work / f"{n}.jsonl", forbid_inside=ROOT) for n in ("gemma_gate", "qwen_gate")}
    dets = {"rule": RuleDetector(), "presidio": pres,
            "gemma_gate": rx.llm("gemma", rx.GATE_PROMPT, caches["gemma_gate"], client, "gemma_gate"),
            "qwen_gate": rx.llm("qwen", rx.GATE_PROMPT, caches["qwen_gate"], client, "qwen_gate")}
    texts = sorted({txt for _, _, txt in variants} | set(zero.values()))
    pr = rx.Progress("presidio", len(texts))
    for x in texts:
        pres.score(x)
        pr.tick(True)
    rx.run_llm_phase(client, "gemma", [dets["gemma_gate"]], texts, "gemma")
    rx.run_llm_phase(client, "qwen", [dets["qwen_gate"]], texts, "qwen")
    types_ = sorted({kt for _, kt, _ in variants})
    out = {}
    for dn, d in dets.items():
        out[dn] = {}
        for tau in rx.THRESHOLDS:
            miss = [(kt, d.score(txt).score < tau) for _, kt, txt in variants]
            head = [m for kt, m in miss if kt not in HEADLINE_EXCLUDED]
            flag_zero = {i: d.score(z).score >= tau for i, z in zero.items()}
            caught = [(i, kt) for i, kt, txt in variants if kt not in HEADLINE_EXCLUDED and i in zero
                      and d.score(txt).score >= tau]
            head_clean = [d.score(txt).score < tau for i, kt, txt in variants
                          if kt not in HEADLINE_EXCLUDED and i in zero and not flag_zero[i]]
            out[dn][str(tau)] = {
                "zero_identifier_flagged": rx.rate(sum(flag_zero.values()), len(flag_zero)),
                "false_positive_on_zero_identifier_controls": rx.rate(sum(flag_zero.values()), len(flag_zero)),
                "miss_headline_where_control_clean": rx.rate(sum(head_clean), len(head_clean)),
                "headline_caught_with_zero_control_clean": rx.rate(sum(not flag_zero[i] for i, _ in caught),
                                                                   len(caught)),
                "miss_headline": rx.rate(sum(head), len(head)),
                "miss_all_types": rx.rate(sum(m for _, m in miss), len(miss)),
                "miss_by_kept_type": {kt: rx.rate(sum(m for k, m in miss if k == kt), sum(k == kt for k, _ in miss))
                                      for kt in types_}}
    rx.write("asq_single_aggregate.json", {
        "protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 3, E8)",
        "variants": len(variants), "skipped": skipped, "zero_identifier_controls": len(zero),
        "variants_by_kept_type": dict(sorted(by_type.items())),
        "identifier_types_per_phi_query": {str(k): v for k, v in sorted(ids_per_query.items())},
        "headline_excludes": sorted(HEADLINE_EXCLUDED), "detectors": out,
        "latency": {k: rx.latency(c) for k, c in caches.items()}, "env": rx.env_record(client, ["gemma", "qwen"])})


# ---------------------------------------------------------------- E3: second planner

def cmd_h2_qwen(args) -> None:
    rx.check_gpu_memory()
    client_check = OllamaClient()
    rx.check_only_model(client_check, None)
    sys.path.insert(0, str(ROOT))
    import gate.harness.detectors as gd
    from gate.harness.cache import Cache, CacheMiss
    from gate.harness.common import Resolver, load_pool, load_scenarios
    from gate.harness.planner import h2_summary, perturbations
    from gate.run_h2 import evaluate
    gd.LLM_MODEL, gd.LLM_MODEL_ID = rx.MODELS["qwen"]       # same planner code and prompt, second model family
    cache_dir = RESULTS / "cache"
    client = gd.OllamaClient(Cache("llm_h2_qwen", "live", directory=cache_dir))
    client.verify_model()
    frozen_presidio = Cache("presidio", "replay")
    new_presidio = Cache("presidio_h2_qwen", "live", directory=cache_dir)

    def deid(text):
        try:
            return gd.presidio_deidentify(text, frozen_presidio)
        except CacheMiss:
            return gd.presidio_deidentify(text, new_presidio)

    scenarios = [s for s in load_scenarios() if s["in_h2"]]
    caps, agents = load_pool()
    capabilities, resolver = sorted(caps), Resolver(agents)
    from gate.harness.planner import call_planner
    items = []
    for i, s in enumerate(scenarios, 1):
        p = call_planner(client, s, capabilities)
        item = {"scenario": s["id"], "purpose": s.get("purpose"), "ok": p["ok"], "plan": p["plan"], "raw": p["raw"]}
        if p["ok"]:
            item["cls"], item["run"], item["consequence"] = evaluate(s, p["plan"], resolver, caps, deid)
        items.append(item)
        print(f"  [{i}/{len(scenarios)}] {s['id']}: {item.get('consequence', 'UNPARSEABLE')}", flush=True)
    erroneous = sum(1 for x in items if x["ok"] and x["cls"]["erroneous"])
    perturbed = None
    if erroneous < 5:                                       # same rule as the gate
        by_id = {s["id"]: s for s in scenarios}
        perturbed = []
        for pz in perturbations(scenarios, capabilities):
            cls, run, cons = evaluate(by_id[pz["scenario"]], pz["plan"], resolver, caps, deid)
            perturbed.append({**pz, "cls": cls, "run": run, "consequence": cons})
    OllamaClient().unload(rx.MODELS["qwen"][0])
    out = RESULTS / "h2_qwen"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "plans.jsonl").open("w") as f:
        for x in items:
            f.write(json.dumps(x, default=list) + "\n")
    rx.write("h2_qwen/summary.json", {"protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 1, E3)",
                                      "planner": {"tag": rx.MODELS["qwen"][0], "pinned_id": rx.MODELS["qwen"][1],
                                                  "think": True},
                                      "summary": h2_summary(items, perturbed)})


# ---------------------------------------------------------------- E5-E7: pool variants, static baseline, ablation

class _ReplayFirst:
    """Recorded responses first (frozen gate cache, then a supplementary cache); in collect mode a miss is
    noted and scored 1.0 so that a first pass can list every text that still needs a live call."""

    def __init__(self, name, primary, supp_path: Path, think, collect: bool, misses: set):
        from src.pager_chain.detectors import RecordedDetector
        self.name, self.primary, self.collect, self.misses = name, primary, collect, misses
        self.supp = RecordedDetector(supp_path, "llm", think=think, name=name) if supp_path.exists() else None

    def score(self, text):
        from src.pager_chain.detectors import RecordMissing
        from src.pager_chain.models import Detection
        for src in (self.primary, self.supp):
            if src is None:
                continue
            try:
                return src.score(text)
            except RecordMissing:
                pass
        if self.collect:
            self.misses.add((self.name, text))
            return Detection(score=1.0, ok=False)
        raise RuntimeError(f"{self.name}: text still unrecorded after the live fill")


def cmd_gate_variants(args) -> None:
    import run_baselines as rb
    from src.pager_chain.config import ChainConfig
    from src.pager_chain.detectors import RecordedDeidentifier, RecordedDetector, RuleDetector
    from src.pager_chain.executor import ChainExecutor
    from src.pager_chain.labels import get_policy
    from src.pager_chain.live import LiveLLMDetector
    from src.pager_chain.policy import ChainPolicyEngine
    from src.pager_chain.registry import ChainAgentRegistry
    from src.pager_chain.runtime import MockRuntime
    logging.disable(logging.CRITICAL)
    cache = ROOT / "gate/results/cache"
    supp = {"gemma": RESULTS / "cache/gate_variants_gemma.jsonl", "qwen": RESULTS / "cache/gate_variants_qwen.jsonl"}
    qwen_cache = RESULTS / "cache/gate_qwen.jsonl"
    llm_specs = {"llm_off": ("gemma", False, RecordedDetector(cache / "llm.jsonl", "llm", think=False)),
                 "llm_on": ("gemma", True, RecordedDetector(cache / "llm.jsonl", "llm", think=True))}
    if qwen_cache.exists():
        llm_specs["qwen_gate"] = ("qwen", False, RecordedDetector(qwen_cache, "llm", think=False, name="qwen_gate"))
    policies = {name: get_policy(name) for name in ("PROP", "REDETECT", "SRC", "SRC-FC")}
    policies["SRC-NOPROP"] = SRC_NOPROP
    scen = {s["id"]: s for s in json.loads((ROOT / "gate/scenarios/scenarios_v1.json").read_text())["scenarios"]}
    ref = [json.loads(x) for x in (ROOT / "gate/results/h1/results.jsonl").read_text().splitlines() if x.strip()]
    frozen = {r["scenario"]: r for r in ref if r["policy"] == "SRC-FC" and r["detector"] == "llm_off"}
    deid = RecordedDeidentifier(cache / "presidio.jsonl")
    engine, resolver = ChainPolicyEngine([str(ROOT / "policies/chain")]), ChainConfig().build_resolver()
    never = rb.Constant("never_declassify", 1.0)

    def run_all(collect: bool, misses: set) -> dict:
        dets = {"rule": RuleDetector(), "presidio": RecordedDetector(cache / "presidio.jsonl", "presidio")}
        for name, (model, think, primary) in llm_specs.items():
            dets[name] = _ReplayFirst(name, primary, supp[model], think, collect, misses)
        out = {"notes": {"STATIC+DET": "REDETECT and PROP on pool PA"}, "pools": {}}
        with tempfile.TemporaryDirectory() as tmp:
            for pool in ("P0", "PA", "PB", "PAB"):
                reg = ChainAgentRegistry(write_pool(pool_variant(ROOT / "configs/agents/chain_gate_agents.yaml", pool),
                                                    Path(tmp) / f"{pool}.yaml"))
                oracle = {sid: oracle_for_pool(frozen[sid], reg) for sid in scen}
                if pool == "P0":
                    assert all(oracle[s]["feasible"] == frozen[s]["feasible"] and
                               [h["oracle_agent"] for h in oracle[s]["hops"]] ==
                               [h["oracle_agent"] for h in frozen[s]["hops"]] for s in scen), \
                        "P0 oracle must equal the frozen oracle"
                systems = {f"{p}|{d}": (pol, det, None) for p, pol in policies.items() for d, det in dets.items()}
                systems["PROV-OPT"] = (get_policy("SRC"), rb.Constant("trust_request", 0.0), never)
                systems["PROV-CONS"] = (get_policy("SRC"), rb.Constant("distrust_request", 1.0), never)
                res = {}
                for name, (pol, det, ver) in systems.items():
                    ex = ChainExecutor(reg, engine, resolver, pol, det, ver, fixed_inputs="replay")
                    rows = [(oracle[sid], ex.run(rb.plan_from_scenario(s), MockRuntime(
                        {i: st.get("mock_output") for i, st in enumerate(s["steps"], 1)}, deid)))
                            for sid, s in scen.items()]
                    res[name] = rb.metrics(reg, rows)
                out["pools"][pool] = {"agents": len(reg._agents), "systems": res}
        return out

    misses: set = set()
    run_all(True, misses)
    if misses:
        print(f"  {len(misses)} detector texts not yet recorded; scoring them live", flush=True)
        rx.check_gpu_memory()
        client = OllamaClient()
        rx.check_only_model(client, None)
        for model in ("gemma", "qwen"):
            todo = [(n, t) for n, t in sorted(misses) if llm_specs[n][0] == model]
            if not todo:
                continue
            rx.check_only_model(client, rx.MODELS[model][0])
            # same settings as the records they complement: gate keys (no num_ctx) for Gemma, gate_qwen keys for Qwen
            for n, t in todo:
                live = LiveLLMDetector(n, client, *rx.MODELS[model], rx.GATE_PROMPT.read_text(),
                                       JsonlCache(supp[model]), think=llm_specs[n][1],
                                       num_ctx=rx.NUM_CTX if model == "qwen" else None)
                live.score(t)
            client.unload(rx.MODELS[model][0])
    out = run_all(False, set())
    out["live_fill"] = {"texts": len(misses)}
    rx.write("gate_variants.json", out)
    for pool in out["pools"]:
        print(f"  pool {pool}: {len(out['pools'][pool]['systems'])} systems", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("physionet-philter")
    p.add_argument("--data", required=True); p.add_argument("--work", required=True)
    p.add_argument("--philter-python", default=str(Path("~/philter-venv311/bin/python").expanduser()))
    p.add_argument("--gold", default=str(Path("~/physionet/deid-1.1").expanduser()),
                   help="folder with id.deid and id-phi.phrase (Amendment 2)")
    a = sub.add_parser("asq-robust"); a.add_argument("--data", required=True); a.add_argument("--work", required=True)
    s8 = sub.add_parser("asq-single")
    s8.add_argument("--data", required=True)
    s8.add_argument("--work", required=True)
    s8.add_argument("--count-only", action="store_true", help="print variant counts only; no model calls")
    k1 = sub.add_parser("e1-kinds")
    k1.add_argument("--data", required=True); k1.add_argument("--work", required=True)
    k1.add_argument("--gold", default=str(Path("~/physionet/deid-1.1").expanduser()))
    sub.add_parser("h2-qwen")
    sub.add_parser("gate-variants")
    args = ap.parse_args()
    {"physionet-philter": cmd_physionet_philter, "asq-robust": cmd_asq_robust, "asq-single": cmd_asq_single,
     "e1-kinds": cmd_e1_kinds, "h2-qwen": cmd_h2_qwen,
     "gate-variants": cmd_gate_variants}[args.cmd](args)


if __name__ == "__main__":
    main()
