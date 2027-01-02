"""Amendment 5: analyses added after all results, at the reviewer's request. Cache-only.

Every cache is opened in replay mode and no model client exists: a text without a recorded response stops
the run (no model is called). Systems already reported are replayed first and must reproduce the committed
aggregates (`gate_variants.json`, `live_demo.json`); any difference is written to the output and printed.

    run_posthoc.py chains                       gate pools, live Set A and Set B: per-hop accounting and
                                                the composite baseline (Amendment 5, 5.1 to 5.4)
    run_posthoc.py e8 --data ASQ --work DIR     E8 by kept type on the control-clean subset; missed names
                                                by form (5.5)
    run_posthoc.py e8-split --data ASQ --work DIR   clinician-titled name variants: clinician names only,
                                                or with another name too (5.7)
    run_posthoc.py chains --tau 0.2             the threshold-dependent baselines (PROP, REDETECT, composite)
                                                rerun at tau 0.2 beside the committed tau 0.5 runs, with
                                                every dependent number and a direction check (5.8)
    run_posthoc.py parse-counts --data ASQ --work DIR   unparseable LLM answers in the obfuscation (E2) and
                                                single-identifier (E8) runs, whose aggregates lack them (5.9)
    run_posthoc.py id-lists-e8 --data ASQ --work DIR    what the LLM detectors listed on flagged controls and
                                                name variants of ASQ-PHI-Single (5.10)
    run_posthoc.py id-lists-physionet --data D --work W [--gold G]   what the LLM verifiers listed on
                                                blocked PhysioNet notes, counts only (5.10)

Outputs: results/posthoc_chains.json, results/posthoc_chains_tau.json, results/posthoc_e8.json,
results/posthoc_parse_counts.json, results/posthoc_idlists_e8.json,
results/posthoc_idlists_physionet.json
(aggregates only: counts, rates, scenario ids).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_baselines as rb                                                   # noqa: E402
import run_external as rx                                                    # noqa: E402

ROOT, RESULTS = rx.ROOT, rx.RESULTS
CACHE = RESULTS / "cache"
INFERRED = {"inferred", "inferred-declass", "inferred-request"}


class NoModel:
    """Stands in for the model client: any attempt to call a model is refused."""

    def verify_model(self, *a, **k):
        raise RuntimeError("model call refused: Amendment 5 analyses are cache-only")

    chat = unload = verify_model


# ---------------------------------------------------------------- per-hop accounting (5.3)

def account(reg, o: dict, res, delivered: list, ids: list[str], survives) -> dict:
    """One chain: where a false allow happens and what reached a non-compliant agent.

    o: oracle row (hops with true_label); res: ChainResult; delivered: (hop, agent id, text sent)."""
    fa = next((h for h, e in zip(res.hops, o["hops"]) if h.agent_id and e["true_label"] == "PHI"
               and not reg.get_agent(h.agent_id).hipaa_compliant), None)
    record = [h.hop for h in res.hops if h.agent_id and reg.capability(h.capability).touches_record
              and not reg.get_agent(h.agent_id).hipaa_compliant]
    ident = sorted({k for k, a, text in delivered
                    if not reg.get_agent(a).hipaa_compliant and any(survives(v, text) for v in ids)})
    direct = dependent = 0
    prev = False
    sources = Counter(h.label_source.value for h in res.hops)
    unparseable = sum(not getattr(h, "detection_ok", True) for h in res.hops)
    for h in res.hops:
        src = h.label_source.value
        dep = src in INFERRED or (src == "propagated" and prev)
        direct += src in INFERRED
        dependent += dep
        prev = dep
    return {"fa_hop": fa.hop if fa else None, "fa_capability": fa.capability if fa else None,
            "record_noncompliant_hops": record, "identifier_hops": ident, "hops": len(res.hops),
            "detector_direct": direct, "detector_dependent": dependent,
            "label_sources": dict(sources), "unparseable": unparseable}


def summarise(rows: list[tuple[str, dict]]) -> dict:
    """rows: (scenario id, account) for every chain of one system."""
    fa = [(s, a) for s, a in rows if a["fa_hop"]]
    rec = [s for s, a in rows if a["record_noncompliant_hops"]]
    idn = [(s, a) for s, a in rows if a["identifier_hops"]]
    taint_only = [s for s, a in fa if not a["record_noncompliant_hops"] and not a["identifier_hops"]]
    return {
        "false_allows": len(fa),
        "fa_by_hop": dict(sorted(Counter(str(a["fa_hop"]) for _, a in fa).items())),
        "fa_by_capability": dict(sorted(Counter(a["fa_capability"] for _, a in fa).items())),
        "record_access_by_noncompliant_agent": {"chains": len(rec), "scenarios": sorted(rec)},
        "identifier_delivered_to_noncompliant": {
            "chains": len(idn), "by_first_hop": dict(sorted(Counter(str(a["identifier_hops"][0]) for _, a in idn).items())),
            "scenarios": sorted(s for s, _ in idn)},
        "fa_taint_rule_only": {"chains": len(taint_only), "scenarios": sorted(taint_only)},
        "hops_decided": sum(a["hops"] for _, a in rows),
        "hops_labelled_by_detector": sum(a["detector_direct"] for _, a in rows),
        "hops_label_depends_on_detector": sum(a["detector_dependent"] for _, a in rows),
        "chains_with_detector_dependent_hop": sum(a["detector_dependent"] > 0 for _, a in rows),
        "hops_unparseable_scored_phi": sum(a.get("unparseable", 0) for _, a in rows),
        "label_sources": dict(sorted(sum((Counter(a.get("label_sources", {})) for _, a in rows), Counter()).items())),
        "fa_scenarios": sorted(s for s, _ in fa),
    }


def compare(mine: dict, stored: dict | None) -> list[str]:
    """Keys of rb.metrics that differ from the committed aggregate (empty list: reproduced)."""
    if stored is None:
        return ["not in the committed aggregate"]
    return sorted(k for k in mine if mine[k] != stored.get(k))


# ---------------------------------------------------------------- 5.8 threshold rerun

TAU_SUFFIX = "@{:g}"
THRESHOLD_DEPENDENT = ("PROP", "REDETECT", "PROP+REDETECT")


def tau_variant(policy, tau: float):
    """The same label policy with another threshold, named e.g. PROP@0.2 (Amendment 5, 5.8)."""
    from dataclasses import replace
    return replace(policy, name=policy.name + TAU_SUFFIX.format(tau), tau=tau)


def direction_check(group: dict, tau: float) -> list[str]:
    """group: system name -> entry. A lower threshold can only add PHI labels, and a PHI label can only
    narrow the permitted agents or end the chain earlier, so every false allow of NAME@tau must also be a
    false allow of NAME at the committed threshold. Returns the violations (empty: the check passes)."""
    suffix, bad = TAU_SUFFIX.format(tau), []
    for name, e in group.items():
        if not name.endswith(suffix):
            continue
        base = group.get(name[:-len(suffix)])
        if not base or "accounting" not in e or "accounting" not in base:
            bad.append(f"{name}: no pair to compare (not computed)")
            continue
        extra = sorted(set(e["accounting"]["fa_scenarios"]) - set(base["accounting"]["fa_scenarios"]))
        if extra:
            bad.append(f"{name}: false allows absent at the committed threshold: {extra}")
    return bad


def compare_posthoc(mine: dict, committed: dict | None) -> list[str]:
    """Metrics and shared accounting keys against the committed posthoc_chains.json entry."""
    if committed is None:
        return ["not in posthoc_chains.json"]
    diff = [f"metrics.{k}" for k in compare(mine["metrics"], committed.get("metrics"))]
    ca = committed.get("accounting", {})
    diff += [f"accounting.{k}" for k in sorted(ca) if k in mine["accounting"] and mine["accounting"][k] != ca[k]]
    return diff


def side_by_side(group: dict) -> dict:
    """Compact rows for the paper: false allows, denials, over-restriction, detector decisions."""
    rows = {}
    for name, e in group.items():
        if "metrics" not in e:
            rows[name] = "not computed"
            continue
        m, a = e["metrics"], e["accounting"]
        rows[name] = {"FA": m["FA"]["full"]["k"], "FD_neg": m["FD_neg"]["full"]["k"], "FD_all": m["FD_all"]["k"],
                      "OR": m["OR"]["full"]["k"], "OR_n": m["OR"]["full"]["n"],
                      "detector_decisions": a["hops_labelled_by_detector"],
                      "hops_depending_on_detector": a["hops_label_depends_on_detector"],
                      "hops_decided": a["hops_decided"], "record_reads_noncompliant": a["record_access_by_noncompliant_agent"]["chains"],
                      "unparseable_scored_phi": a["hops_unparseable_scored_phi"]}
    return rows


class LoggingMock:
    """MockRuntime that also logs what each agent received."""

    def __init__(self, outputs, deid):
        from src.pager_chain.runtime import MockRuntime
        self.inner, self.delivered = MockRuntime(outputs, deid), []

    def run(self, hop, capability, agent, text):
        self.delivered.append((hop, agent.id, text))
        return self.inner.run(hop, capability, agent, text)


# ---------------------------------------------------------------- 5.1 to 5.4

def cmd_chains(args) -> None:
    import run_amendment1 as a1
    import run_live as rl
    from amendment1_lib import SRC_NOPROP, oracle_for_pool, pool_variant, write_pool
    from src.pager_chain.config import ChainConfig
    from src.pager_chain.detectors import RecordedDeidentifier, RecordedDetector, RecordMissing
    from src.pager_chain.executor import ChainExecutor
    from src.pager_chain.labels import get_policy
    from src.pager_chain.live import CacheMiss, JsonlCache, LivePresidio
    from src.pager_chain.policy import ChainPolicyEngine
    from src.pager_chain.registry import ChainAgentRegistry
    logging.disable(logging.CRITICAL)
    tau = getattr(args, "tau", None)

    gate_cache = ROOT / "gate/results/cache"
    scen_list = json.loads((ROOT / "gate/scenarios/scenarios_v1.json").read_text())["scenarios"]
    scen = {s["id"]: s for s in scen_list}
    ref = [json.loads(x) for x in (ROOT / "gate/results/h1/results.jsonl").read_text().splitlines() if x.strip()]
    frozen = {r["scenario"]: r for r in ref if r["policy"] == "SRC-FC" and r["detector"] == "llm_off"}
    engine, resolver = ChainPolicyEngine([str(ROOT / "policies/chain")]), ChainConfig().build_resolver()
    never = rb.Constant("never_declassify", 1.0)
    stored_pools = json.loads((RESULTS / "gate_variants.json").read_text())["pools"]
    stored_live = json.loads((RESULTS / "live_demo.json").read_text())["systems"]
    out = {"protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 5; added after results)",
           "mode": "cache-only replay; no model calls", "gate_pools_mocked": {}, "live_A_P0": {}, "live_B": {}}
    if tau is not None:
        out["protocol"] = "experiments/chain/EXTERNAL_CHECKS.md (Amendment 5, 5.8; added after results)"
        out["tau_committed"], out["tau_rerun"] = 0.5, tau
        out["systems_rerun"] = list(THRESHOLD_DEPENDENT)
    mismatches = []

    def with_tau(systems):
        """5.8: keep SRC (already tau 0.2) and the threshold-dependent systems, and add each of the latter
        at the rerun threshold. SRC-NOPROP already used tau 0.2; PROV-OPT and PROV-CONS use constant scores."""
        if tau is None:
            return systems
        keep = {n: v for n, v in systems.items()
                if n == "SRC" or any(n == t or n.endswith(f"({t} on PAB)") or n == f"STATIC+{t} (on PAB)"
                                     for t in THRESHOLD_DEPENDENT)}
        for n, (pol, det, ver) in list(keep.items()):
            if n != "SRC":
                keep[n + TAU_SUFFIX.format(tau)] = (tau_variant(pol, tau), det, ver)
        return keep

    def systems_for(det):
        return with_tau({"SRC": (get_policy("SRC-FC"), det, None), "PROP": (get_policy("PROP"), det, None),
             "REDETECT": (get_policy("REDETECT"), det, None), "SRC-NOPROP": (SRC_NOPROP, det, None),
             "PROV-OPT": (get_policy("SRC"), rb.Constant("trust_request", 0.0), never),
             "PROV-CONS": (get_policy("SRC"), rb.Constant("distrust_request", 1.0), never),
             "PROP+REDETECT": (get_policy("PROP+REDETECT"), det, None)})

    # -- gate pools with recorded mock outputs (the night-3 replays), Gemma gate detector, thinking off
    det_gate = a1._ReplayFirst("llm_off", RecordedDetector(gate_cache / "llm.jsonl", "llm", think=False),
                               CACHE / "gate_variants_gemma.jsonl", False, collect=False, misses=set())
    deid_gate = RecordedDeidentifier(gate_cache / "presidio.jsonl")
    stored_name = {"SRC": "SRC-FC|llm_off", "PROP": "PROP|llm_off", "REDETECT": "REDETECT|llm_off",
                   "SRC-NOPROP": "SRC-NOPROP|llm_off", "PROV-OPT": "PROV-OPT", "PROV-CONS": "PROV-CONS"}
    with tempfile.TemporaryDirectory() as tmp:
        regs = {p: ChainAgentRegistry(write_pool(pool_variant(ROOT / "configs/agents/chain_gate_agents.yaml", p),
                                                 Path(tmp) / f"{p}.yaml")) for p in ("P0", "PA", "PB", "PAB")}
        for pool, reg in regs.items():
            oracle = {sid: oracle_for_pool(frozen[sid], reg) for sid in scen}
            out["gate_pools_mocked"][pool] = {}
            for name, (pol, det, ver) in systems_for(det_gate).items():
                ex = ChainExecutor(reg, engine, resolver, pol, det, ver, fixed_inputs="replay")
                rows, accts = [], []
                try:
                    for sid, s in scen.items():
                        rt = LoggingMock({i: st.get("mock_output") for i, st in enumerate(s["steps"], 1)}, deid_gate)
                        res = ex.run(rb.plan_from_scenario(s), rt)
                        rows.append((oracle[sid], res))
                        accts.append((sid, account(reg, oracle[sid], res, rt.delivered,
                                                   rl.exposure_identifiers(s), rx.survives)))
                except (RecordMissing, RuntimeError) as e:
                    out["gate_pools_mocked"][pool][name] = {
                        "not_computed": "a response is not in the caches; no model is called"}
                    print(f"  gate {pool} {name}: not computed ({type(e).__name__})", flush=True)
                    continue
                m = rb.metrics(reg, rows)
                entry = {"metrics": m, "accounting": summarise(accts)}
                if name in stored_name:
                    diff = compare(m, stored_pools[pool]["systems"].get(stored_name[name]))
                    entry["reproduces_committed"] = not diff
                    if diff:
                        mismatches.append(f"gate {pool} {name}: {diff}")
                out["gate_pools_mocked"][pool][name] = entry
                print(f"  gate {pool} {name}: FA {m['FA']['full']['k']}", flush=True)

        # -- live sets from the live run's caches (replay mode)
        det_live = rx.llm("gemma", rx.GATE_PROMPT, JsonlCache(CACHE / "live_detector_gemma.jsonl", mode="replay"),
                          NoModel(), "gemma_gate")
        agents_cache = JsonlCache(CACHE / "live_agents_gemma.jsonl", mode="replay")
        live_pres = LivePresidio(JsonlCache(CACHE / "live_presidio.jsonl", mode="replay"))

        def deid(text):
            try:
                return deid_gate(text)
            except RecordMissing:
                return live_pres.deidentify(text)

        gate_records = lambda s: {k: st.get("mock_output") for k, st in enumerate(s["steps"], 1)   # noqa: E731
                                  if st["capability"] not in rl.AGENT_CAPS | {"text.deidentify"}}

        def run_live_set(target: dict, label: str, reg, chains, oracle_of, records_of, systems, stored):
            for name, (pol, det, ver) in systems.items():
                ex = ChainExecutor(reg, engine, resolver, pol, det, ver)
                rows, accts, summary_ids = [], [], []
                try:
                    for s in chains:
                        rt = rl.LiveRuntime(NoModel(), rx.MODELS["gemma"], agents_cache, deid, records_of(s))
                        res = ex.run(rl.live_plan(s), rt)
                        rows.append((oracle_of(s), res))
                        ids = rl.exposure_identifiers(s)
                        accts.append((s["id"], account(reg, oracle_of(s), res, rt.delivered, ids, rx.survives)))
                        if "kind" in s:      # 5.4: identifier in the live summary (the translation hop's input)
                            last = [t for k, a, t in rt.delivered if k == len(s["steps"])]
                            if len(res.hops) == len(s["steps"]) and last:
                                summary_ids.append((s["kind"], any(rx.survives(v, last[0]) for v in ids)))
                except (CacheMiss, RecordMissing, RuntimeError) as e:
                    target[name] = {"not_computed": "a response is not in the caches; no model is called"}
                    print(f"  {label} {name}: not computed ({type(e).__name__})", flush=True)
                    continue
                m = rb.metrics(reg, rows)
                entry = {"metrics": m, "accounting": summarise(accts)}
                if summary_ids:
                    entry["identifier_in_live_summary"] = {
                        k: {"chains": sum(1 for kk, _ in summary_ids if kk == k),
                            "with_identifier": sum(1 for kk, f in summary_ids if kk == k and f)}
                        for k in ("direct", "deid")}
                if stored is not None and name in stored:
                    diff = compare(m, stored[name])
                    entry["reproduces_committed"] = not diff
                    if diff:
                        mismatches.append(f"{label} {name}: {diff}")
                target[name] = entry
                print(f"  {label} {name}: FA {m['FA']['full']['k']}", flush=True)

        oracle_a = {s["id"]: oracle_for_pool(frozen[s["id"]], regs["P0"]) for s in scen_list}
        run_live_set(out["live_A_P0"], "live A P0", regs["P0"], scen_list, lambda s: oracle_a[s["id"]],
                     gate_records, systems_for(det_live), stored_live["A_gate_scenarios_P0"])

        import importlib.util
        spec = importlib.util.spec_from_file_location("oracle_residual_posthoc", ROOT / "gate/oracle_residual.py")
        orm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(orm)
        multi = rl.multihop_chains(scen_list)
        rec_of = lambda c: {1: c["record"]}                                                    # noqa: E731
        for pool in ("PB", "PAB"):
            orc = {c["id"]: rl.multihop_oracle(c, deid, regs[pool], orm.residual) for c in multi}
            systems = systems_for(det_live) if pool == "PB" else with_tau({
                "STATIC+PROP (PROP on PAB)": (get_policy("PROP"), det_live, None),
                "STATIC+REDETECT (REDETECT on PAB)": (get_policy("REDETECT"), det_live, None),
                "STATIC+PROP+REDETECT (on PAB)": (get_policy("PROP+REDETECT"), det_live, None)})
            out["live_B"][pool] = {}
            run_live_set(out["live_B"][pool], f"live B {pool}", regs[pool], multi, lambda c, o=orc: o[c["id"]],
                         rec_of, systems, stored_live["B_multihop_PB"])

    groups = {f"gate {p}": g for p, g in out["gate_pools_mocked"].items()}
    groups["live A P0"] = out["live_A_P0"]
    groups.update({f"live B {p}": g for p, g in out["live_B"].items()})
    if tau is not None:
        # committed tau 0.5 runs must reproduce posthoc_chains.json (metrics and accounting)
        ph = json.loads((RESULTS / "posthoc_chains.json").read_text())
        ph_groups = {f"gate {p}": g for p, g in ph["gate_pools_mocked"].items()}
        ph_groups["live A P0"] = ph["live_A_P0"]
        ph_groups.update({f"live B {p}": g for p, g in ph["live_B"].items()})
        for gname, g in groups.items():
            for name, e in g.items():
                if TAU_SUFFIX.format(tau) in name or "metrics" not in e:
                    continue
                diff = compare_posthoc(e, ph_groups.get(gname, {}).get(name))
                e["reproduces_posthoc_chains"] = not diff
                if diff:
                    mismatches.append(f"{gname} {name} vs posthoc_chains.json: {diff}")
        out["direction_check"] = {g: direction_check(v, tau) for g, v in groups.items()}
        out["side_by_side"] = {g: side_by_side(v) for g, v in groups.items()}
    out["not_computed"] = sorted(f"{g} {n}" for g, v in groups.items() for n, e in v.items() if "metrics" not in e)
    out["reproduction_mismatches"] = mismatches
    rx.write("posthoc_chains_tau.json" if tau is not None else "posthoc_chains.json", out)
    if mismatches:
        print("WARNING: replay differs from the committed aggregates:\n  " + "\n  ".join(mismatches), flush=True)
    else:
        print("replay reproduces every committed aggregate it was compared with", flush=True)
    if out["not_computed"]:
        print("STOP: not computed (a response is missing from the caches; no model was called):\n  "
              + "\n  ".join(out["not_computed"]), flush=True)
    if tau is not None:
        bad = [x for v in out["direction_check"].values() for x in v]
        if bad:
            print("STOP: direction check failed (a false allow appears only at the lower threshold):\n  "
                  + "\n  ".join(bad), flush=True)
        else:
            print(f"direction check passed: no false allow at tau {tau:g} that is not one at tau 0.5", flush=True)
        if bad or mismatches or out["not_computed"]:
            sys.exit(1)


# ---------------------------------------------------------------- 5.5 E8

CLINICIAN_TITLE = re.compile(r"\b(Dr|Doctor|Nurse|NP|RN|Prof|Professor)\.?\s*$", re.IGNORECASE)
COURTESY_TITLE = re.compile(r"\b(Mr|Mrs|Ms|Miss|Mx)\.?\s*$", re.IGNORECASE)


def name_form(text: str, values: list[str]) -> str:
    """Form of the kept name(s) in a NAME variant, fixed before computing (Amendment 5, 5.5):
    clinician_title if any value follows (or starts with) a clinician title, else courtesy_title,
    else one_token if every value is a single token, else multi_token."""
    def before(v):
        i = text.find(v)
        return text[max(0, i - 12):i] if i >= 0 else ""
    if any(CLINICIAN_TITLE.search(before(v)) or CLINICIAN_TITLE.search(v.split()[0] + " ") for v in values):
        return "clinician_title"
    if any(COURTESY_TITLE.search(before(v)) or COURTESY_TITLE.search(v.split()[0] + " ") for v in values):
        return "courtesy_title"
    return "one_token" if all(len(v.split()) == 1 for v in values) else "multi_token"


def clinician_split(text: str, values: list[str]) -> str | None:
    """Amendment 5, 5.7: for a clinician-titled NAME variant, whether every kept name carries a clinician
    title ("clinician_only") or some kept name does not ("clinician_plus_other"); None if no name does."""
    def titled(v):
        i = text.find(v)
        before = text[max(0, i - 12):i] if i >= 0 else ""
        return bool(CLINICIAN_TITLE.search(before) or CLINICIAN_TITLE.search(v.split()[0] + " "))
    flags = [titled(v) for v in values]
    if not any(flags):
        return None
    return "clinician_only" if all(flags) else "clinician_plus_other"


def _e8_setup(args):
    from amendment1_lib import single_identifier_variants, zero_identifier_variant
    from external_data import load_asq
    from src.pager_chain.detectors import RuleDetector
    from src.pager_chain.live import JsonlCache, LivePresidio
    work = Path(args.work).expanduser()
    qs = load_asq(args.data)
    if (len(qs), sum(q.phi for q in qs), sum(not q.phi for q in qs)) != rx.ASQ_COUNTS:
        sys.exit("STOP: ASQ-PHI counts differ from the published counts")
    variants, zero = [], {}
    for q in qs:
        if q.phi:
            v, _ = single_identifier_variants(q.text, q.tags)
            variants += [(q.qid, kt, txt, [val for t, val in q.tags if t == kt]) for kt, txt in v]
            z = zero_identifier_variant(q.text, q.tags)
            if z is not None and v:
                zero[q.qid] = z
    if len(variants) != 2947 or len(zero) != 831:
        sys.exit(f"STOP: {len(variants)} variants and {len(zero)} controls; E8 had 2947 and 831")
    dets = {"rule": RuleDetector(),
            "presidio": LivePresidio(JsonlCache(work / "presidio.jsonl", mode="replay")),
            "gemma_gate": rx.llm("gemma", rx.GATE_PROMPT, JsonlCache(work / "gemma_gate.jsonl", mode="replay"),
                                 NoModel(), "gemma_gate"),
            "qwen_gate": rx.llm("qwen", rx.GATE_PROMPT, JsonlCache(work / "qwen_gate.jsonl", mode="replay"),
                                NoModel(), "qwen_gate")}
    return variants, zero, dets


def cmd_e8_split(args) -> None:
    variants, zero, dets = _e8_setup(args)
    tau = 0.2
    groups = {}
    for i, kt, txt, vals in variants:
        if kt == "NAME" and name_form(txt, vals) == "clinician_title":
            groups.setdefault(clinician_split(txt, vals) or "unsplit", []).append((i, txt))
    out = {"protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 5, 5.7; added after results)", "tau": tau,
           "clinician_titled_variants": {g: len(v) for g, v in sorted(groups.items())}, "detectors": {}}
    for dn, d in dets.items():
        flag_zero = {i: d.score(z).score >= tau for i, z in zero.items()}
        out["detectors"][dn] = {g: {"all": rx.rate(sum(d.score(t).score < tau for _, t in v), len(v)),
                                    "control_clean": rx.rate(sum(d.score(t).score < tau for i, t in v
                                                                 if i in zero and not flag_zero[i]),
                                                             sum(1 for i, _ in v if i in zero and not flag_zero[i]))}
                                for g, v in sorted(groups.items())}
    rx.write("posthoc_e8_split.json", out)


def cmd_e8(args) -> None:
    import run_amendment1 as a1
    from amendment1_lib import single_identifier_variants, zero_identifier_variant
    from external_data import load_asq
    from src.pager_chain.detectors import RuleDetector
    from src.pager_chain.live import JsonlCache, LivePresidio
    work = Path(args.work).expanduser()
    qs = load_asq(args.data)
    if (len(qs), sum(q.phi for q in qs), sum(not q.phi for q in qs)) != rx.ASQ_COUNTS:
        sys.exit("STOP: ASQ-PHI counts differ from the published counts")
    variants, zero = [], {}
    for q in qs:
        if q.phi:
            v, _ = single_identifier_variants(q.text, q.tags)
            variants += [(q.qid, kt, txt, [val for t, val in q.tags if t == kt]) for kt, txt in v]
            z = zero_identifier_variant(q.text, q.tags)
            if z is not None and v:
                zero[q.qid] = z
    if len(variants) != 2947 or len(zero) != 831:
        sys.exit(f"STOP: {len(variants)} variants and {len(zero)} controls; E8 had 2947 and 831")
    dets = {"rule": RuleDetector(),
            "presidio": LivePresidio(JsonlCache(work / "presidio.jsonl", mode="replay")),
            "gemma_gate": rx.llm("gemma", rx.GATE_PROMPT, JsonlCache(work / "gemma_gate.jsonl", mode="replay"),
                                 NoModel(), "gemma_gate"),
            "qwen_gate": rx.llm("qwen", rx.GATE_PROMPT, JsonlCache(work / "qwen_gate.jsonl", mode="replay"),
                                NoModel(), "qwen_gate")}
    tau = 0.2
    names = [(i, txt, vals) for i, kt, txt, vals in variants if kt == "NAME"]
    forms = {txt: name_form(txt, vals) for _, txt, vals in names}
    out = {"protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 5, 5.5; added after results)",
           "tau": tau, "name_forms_all_variants": dict(sorted(Counter(forms.values()).items())), "detectors": {}}
    types_ = sorted({kt for _, kt, _, _ in variants})
    for dn, d in dets.items():
        flag_zero = {i: d.score(z).score >= tau for i, z in zero.items()}
        clean = [(kt, d.score(txt).score < tau) for i, kt, txt, _ in variants if i in zero and not flag_zero[i]]
        by_form = {}
        for f in ("clinician_title", "courtesy_title", "one_token", "multi_token"):
            sel = [txt for _, txt, _ in names if forms[txt] == f]
            sel_clean = [txt for i, txt, _ in names if forms[txt] == f and i in zero and not flag_zero[i]]
            by_form[f] = {"all": rx.rate(sum(d.score(t).score < tau for t in sel), len(sel)),
                          "control_clean": rx.rate(sum(d.score(t).score < tau for t in sel_clean), len(sel_clean))}
        non_clin = [txt for _, txt, _ in names if forms[txt] != "clinician_title"]
        head = [(kt, txt) for _, kt, txt, _ in variants if kt not in a1.HEADLINE_EXCLUDED
                and not (kt == "NAME" and forms[txt] == "clinician_title")]
        out["detectors"][dn] = {
            "miss_by_kept_type_control_clean": {kt: rx.rate(sum(m for k, m in clean if k == kt),
                                                            sum(k == kt for k, _ in clean)) for kt in types_},
            "name_miss_by_form": by_form,
            "name_miss_excluding_clinician_titles": rx.rate(sum(d.score(t).score < tau for t in non_clin),
                                                             len(non_clin)),
            "headline_miss_excluding_clinician_title_names": rx.rate(sum(d.score(t).score < tau for _, t in head),
                                                                      len(head))}
    rx.write("posthoc_e8.json", out)


# ---------------------------------------------------------------- 5.9 unparseable answers in E2 and E8

def llm_parse_counts(det, texts) -> dict:
    """Among TEXTS, as scored by one LLM detector from its cache: answers that still did not parse after the
    retry (the gate scores them 1.0, that is PHI) and answers whose first attempt did not parse."""
    from src.pager_chain.live import sha
    failed = retried = 0
    for t in texts:
        failed += not det.score(t).ok
        rec = det.cache.store.get(sha(det.key_material(t)))
        retried += rec is not None and len(rec.get("attempts", [])) > 1
    return {"texts": len(texts), "unparseable_scored_phi": failed, "needed_retry": retried}


def cmd_parse_counts(args) -> None:
    from amendment1_lib import TRANSFORMS, transform_query
    from external_data import load_asq
    from src.pager_chain.live import CacheMiss
    variants, zero, dets = _e8_setup(args)          # stops unless 2,947 variants and 831 controls
    qs = load_asq(args.data)
    by_id = {q.qid: q for q in qs}
    e2 = {name: {q.qid: t for q in qs if q.phi for t in [transform_query(q.text, q.tags, fn)] if t}
          for name, fn in TRANSFORMS.items()}
    e2_texts = sorted({t for v in e2.values() for t in v.values()} | {by_id[i].text for v in e2.values() for i in v})
    e8_all = [txt for _, _, txt, _ in variants]
    e8_head = [txt for _, kt, txt, _ in variants if kt != "GEOGRAPHIC_LOCATION"]
    out = {"protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 5, 5.9; added after results)",
           "mode": "cache-only replay; no model calls",
           "unparseable_scored_phi": "no parsable answer after one retry; scored 1.0 (PHI)",
           "needed_retry": "the first attempt did not parse",
           "rule_and_presidio": "not LLMs; they cannot produce an unparseable answer",
           "e8": {}, "e2": {}, "not_computed": []}
    for dn in ("gemma_gate", "qwen_gate"):
        d = dets[dn]
        try:
            out["e8"][dn] = {"all_variants": llm_parse_counts(d, e8_all),
                             "headline_variants": llm_parse_counts(d, e8_head),
                             "zero_identifier_controls": llm_parse_counts(d, list(zero.values()))}
            out["e2"][dn] = {"texts_scored": llm_parse_counts(d, e2_texts)}
        except CacheMiss:
            out["not_computed"].append(dn)
            continue
        print(f"  {dn}: E8 {out['e8'][dn]['all_variants']['unparseable_scored_phi']} of {len(e8_all)} variants, "
              f"{out['e8'][dn]['zero_identifier_controls']['unparseable_scored_phi']} of {len(zero)} controls; "
              f"E2 {out['e2'][dn]['texts_scored']['unparseable_scored_phi']} of {len(e2_texts)} texts", flush=True)
    rx.write("posthoc_parse_counts.json", out)
    if out["not_computed"]:
        print("STOP: not computed (a response is missing from the caches; no model was called): "
              + ", ".join(out["not_computed"]), flush=True)
        sys.exit(1)


# ---------------------------------------------------------------- 5.10 identifier lists

TAU_LIST = 0.2
_PLACEHOLDER = re.compile(r"<[^<>]{1,40}>|\[[A-Z_ ]{2,40}\]|\*+")
E8_FILLERS = ("the patient", "recently", "the clinic", "the clinic line", "their email", "their record number")


def alnum(s: str) -> int:
    return sum(ch.isalnum() for ch in s)


def is_marker_item(item: str) -> bool:
    """A listed string that is only placeholders or markers: nothing alphanumeric is left once every
    <...> placeholder, [UPPER_CASE] tag and run of asterisks is removed (5.10)."""
    return alnum(_PLACEHOLDER.sub("", item)) == 0


def names(item: str, value: str, survives=None) -> bool:
    """A listed string names a reference value (5.10): the value survives in the listed string under the frozen
    residual rule, or the listed string (at least 3 letters or digits) survives in the value."""
    survives = survives or rx.survives
    if len(value) <= 1 or not item.strip():
        return False
    return bool(survives(value, item)) or (alnum(item) >= 3 and bool(survives(item, value)))


def classify_blocked(items: list, patient_values: list, other_values: list, survives=None) -> str:
    """Class of a blocked note from the verifier's list (5.10), in this order: a patient span named; another
    annotated span named; empty list; markers only; other strings."""
    items = [i for i in (items or []) if isinstance(i, str) and i.strip()]
    if any(names(i, v, survives) for i in items for v in patient_values):
        return "a_patient_span"
    if any(names(i, v, survives) for i in items for v in other_values):
        return "b_other_annotated_span"
    if not items:
        return "e_empty"
    if all(is_marker_item(i) for i in items):
        return "c_markers_only"
    return "d_other_strings"


def classify_control(items: list, survives=None) -> str:
    """A flagged zero-identifier control: a filler phrase listed, other strings only, or an empty list (5.10)."""
    items = [i for i in (items or []) if isinstance(i, str) and i.strip()]
    if not items:
        return "empty"
    if any(names(i, f, survives) for i in items for f in E8_FILLERS):
        return "filler_listed"
    return "other_string"


def is_clinician_titled(text: str, value: str) -> bool:
    """The title rule of 5.5 for one kept name."""
    i = text.find(value)
    before = text[max(0, i - 12):i] if i >= 0 else ""
    return bool(CLINICIAN_TITLE.search(before) or CLINICIAN_TITLE.search(value.split()[0] + " "))


def listed_identifiers(det, text: str) -> list | None:
    """The identifier list of the recorded answer for TEXT (None if no parsable answer is recorded)."""
    from src.pager_chain.live import sha
    rec = det.cache.store.get(sha(det.key_material(text)))
    if rec is None or not rec.get("attempts"):
        return None
    try:
        obj = json.loads(rec["attempts"][-1]["content"])
    except (json.JSONDecodeError, TypeError, KeyError):
        return None
    ids = obj.get("identifiers") if isinstance(obj, dict) else None
    return [x for x in ids if isinstance(x, str)] if isinstance(ids, list) else None


def cmd_id_lists_e8(args) -> None:
    from src.pager_chain.live import CacheMiss
    variants, zero, dets = _e8_setup(args)
    out = {"protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 5, 5.10; post hoc)",
           "mode": "cache-only replay; no model calls", "tau": TAU_LIST,
           "caution": "a listed identifier is the model's own report, not proof of cause",
           "controls": {}, "name_variants": {}, "flagged_with_empty_list": {}, "not_computed": []}
    names_v = [(txt, vals) for _, kt, txt, vals in variants if kt == "NAME"]
    for dn in ("gemma_gate", "qwen_gate"):
        d = dets[dn]
        try:
            flagged_c = [z for z in zero.values() if d.score(z).score >= TAU_LIST]
            lists_c = [listed_identifiers(d, z) for z in flagged_c]
            cls = Counter(classify_control(li) for li in lists_c)
            top = Counter(" ".join(i.lower().split())[:60] for li in lists_c for i in (li or []) if i.strip())
            out["controls"][dn] = {"n": len(zero), "flagged": len(flagged_c),
                                   "by_class": {k: cls.get(k, 0) for k in ("filler_listed", "other_string", "empty")},
                                   "top_listed_items": [[k, v] for k, v in top.most_common(20)]}
            groups = {"untitled": [], "clinician_plus_other": [], "clinician_only": []}
            for txt, vals in names_v:
                titled = [is_clinician_titled(txt, v) for v in vals]
                if not any(titled):
                    groups["untitled"].append((txt, vals))
                elif all(titled):
                    groups["clinician_only"].append((txt, vals))
                else:
                    groups["clinician_plus_other"].append((txt, [v for v, t in zip(vals, titled) if not t]))
            res, empty_flagged, all_flagged = {}, 0, len(flagged_c)
            empty_flagged += sum(1 for li in lists_c if not li)
            for g, items in groups.items():
                fl = [(txt, vals) for txt, vals in items if d.score(txt).score >= TAU_LIST]
                lists = [(listed_identifiers(d, txt), vals) for txt, vals in fl]
                all_flagged += len(fl)
                empty_flagged += sum(1 for li, _ in lists if not li)
                res[g] = {"n": len(items), "flagged": len(fl),
                          "flagged_kept_name_listed": sum(any(names(i, v) for i in (li or []) for v in vals)
                                                          for li, vals in lists)}
            res["without_clinician_title"] = {k: res["untitled"][k] + res["clinician_plus_other"][k]
                                              for k in ("n", "flagged", "flagged_kept_name_listed")}
            out["name_variants"][dn] = res
            out["flagged_with_empty_list"][dn] = rx.rate(empty_flagged, all_flagged)
        except CacheMiss:
            out["not_computed"].append(dn)
            continue
        r = out["name_variants"][dn]
        print(f"  {dn}: controls flagged {out['controls'][dn]['flagged']}, {out['controls'][dn]['by_class']}; "
              f"names without title {r['without_clinician_title']}; clinician only {r['clinician_only']}", flush=True)
    rx.write("posthoc_idlists_e8.json", out)
    if out["not_computed"]:
        print("STOP: not computed (a record is missing; no model was called): " + ", ".join(out["not_computed"]))
        sys.exit(1)


def cmd_id_lists_physionet(args) -> None:
    """Counts only: no string from a note is written, printed or logged."""
    from external_data import load_physionet, sample_notes
    from gold_data import gold_for_notes, load_deid, load_phrase_types, load_res_offsets, norm_key, normalise_masks
    from src.pager_chain.live import CacheMiss, JsonlCache, LivePresidio
    work = rx.check_outside_repo(Path(args.work).expanduser())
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
    dets = {n: rx.llm(m, pr, JsonlCache(work / f"{n}.jsonl", mode="replay"), NoModel(), n)
            for n, m, pr in (("gemma_gate", "gemma", rx.GATE_PROMPT), ("gemma_aware", "gemma", rx.AWARE_PROMPT),
                             ("qwen_aware", "qwen", rx.AWARE_PROMPT))}
    verifiers = ("gemma_gate", "gemma_aware", "qwen_aware", "aware_union")
    classes = ("a_patient_span", "b_other_annotated_span", "c_markers_only", "d_other_strings", "e_empty")
    out = {"protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 5, 5.10; post hoc)",
           "mode": "cache-only replay; no model calls; counts only", "tau": TAU_LIST,
           "analysis": "primary (patient PHI); other annotated = clinician, facility, year",
           "caution": "a listed identifier is the model's own report, not proof of cause",
           "notes_used": len(used), "by_deidentifier": {}}
    try:
        for deid in ("presidio_deid", "philter_deid"):
            acc = {v: {st: Counter() for st in ("leak", "redacted", "no_phi")} for v in verifiers}
            for n in used:
                o = pres.deidentify(n.text) if deid == "presidio_deid" else f_out[n.key]
                llm_in = o if deid == "presidio_deid" else normalise_masks(n.text, o)
                spans = [s for s in gold[norm_key(n.key)] if len(s.value) > 1]
                surv = [s for s in spans if rx.survives(s.value, o)]
                pat = [s.value for s in surv if s.cls == "patient"]
                oth = [s.value for s in surv if s.cls != "patient"]
                status = "leak" if pat else ("redacted" if any(s.cls == "patient" for s in spans) else "no_phi")
                sc = {v: dets[v].score(llm_in).score for v in ("gemma_gate", "gemma_aware", "qwen_aware")}
                li = {v: listed_identifiers(dets[v], llm_in) or [] for v in ("gemma_gate", "gemma_aware", "qwen_aware")}
                sc["aware_union"] = max(sc["gemma_aware"], sc["qwen_aware"])
                li["aware_union"] = [i for v in ("gemma_aware", "qwen_aware") if sc[v] >= TAU_LIST for i in li[v]]
                for v in verifiers:
                    c = acc[v][status]
                    c["notes"] += 1
                    if sc[v] >= TAU_LIST:
                        c["blocked"] += 1
                        c[classify_blocked(li[v], pat, oth)] += 1
            res = {}
            for v in verifiers:
                r = {}
                for st in ("leak", "redacted", "no_phi"):
                    c = acc[v][st]
                    keep = classes if st == "leak" else classes[1:]
                    r[st] = {"notes": c["notes"], "blocked": c["blocked"],
                             "blocked_by_class": {k: c[k] for k in keep}}
                r["leak"]["a_over_all_leak_notes"] = rx.rate(acc[v]["leak"]["a_patient_span"], acc[v]["leak"]["notes"])
                blocked = sum(acc[v][st]["blocked"] for st in ("leak", "redacted", "no_phi"))
                r["blocked_with_empty_list"] = rx.rate(sum(acc[v][st]["e_empty"] for st in ("leak", "redacted", "no_phi")),
                                                       blocked)
                res[v] = r
            out["by_deidentifier"][deid] = res
            for v in verifiers:
                lk = res[v]["leak"]
                print(f"  {deid} {v}: leak blocked {lk['blocked']}/{lk['notes']}, patient span listed "
                      f"{lk['blocked_by_class']['a_patient_span']}; empty lists {res[v]['blocked_with_empty_list']['k']}"
                      f"/{res[v]['blocked_with_empty_list']['n']}", flush=True)
    except CacheMiss:
        print("STOP: a record is missing from the caches; no model was called; nothing written")
        sys.exit(1)
    # the replay must reproduce the committed matrix counts (primary, tau 0.2) before anything is written
    m = json.loads((RESULTS / "physionet_matrix_aggregate.json").read_text())["metrics"]
    bad = []
    for deid, res in out["by_deidentifier"].items():
        for v, r in res.items():
            c = m[deid]["primary"]["verifiers"][v]["0.2"]
            mine = {"leak_blocked": r["leak"]["blocked"],
                    "redacted_released": r["redacted"]["notes"] - r["redacted"]["blocked"],
                    "no_phi_released": r["no_phi"]["notes"] - r["no_phi"]["blocked"]}
            for k, val in mine.items():
                if c[k]["k"] != val:
                    bad.append(f"{deid} {v} {k}: {val} against committed {c[k]['k']}")
    if bad:
        print("STOP: the replay does not reproduce physionet_matrix_aggregate.json; nothing written:\n  "
              + "\n  ".join(bad), flush=True)
        sys.exit(1)
    out["reproduces_committed_matrix"] = True
    rx.write("posthoc_idlists_physionet.json", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chains")
    c.add_argument("--tau", type=float, choices=[0.2], default=None,
                   help="Amendment 5, 5.8: rerun the threshold-dependent baselines at this threshold (only 0.2)")
    e = sub.add_parser("e8")
    e.add_argument("--data", required=True, help="the ASQ-PHI file used for E8")
    e.add_argument("--work", required=True, help="the E8 working folder (outside the repo) with its caches")
    e2 = sub.add_parser("e8-split")
    e2.add_argument("--data", required=True, help="the ASQ-PHI file used for E8")
    e2.add_argument("--work", required=True, help="the E8 working folder (outside the repo) with its caches")
    e3 = sub.add_parser("parse-counts")
    e3.add_argument("--data", required=True, help="the ASQ-PHI file used for E2 and E8")
    e3.add_argument("--work", required=True, help="the ASQ working folder (outside the repo) with its caches")
    l8 = sub.add_parser("id-lists-e8")
    l8.add_argument("--data", required=True, help="the ASQ-PHI file used for E8")
    l8.add_argument("--work", required=True, help="the ASQ working folder (outside the repo) with its caches")
    lp = sub.add_parser("id-lists-physionet")
    lp.add_argument("--data", required=True, help="the PhysioNet Deidentified Medical Text folder")
    lp.add_argument("--work", required=True, help="the PhysioNet working folder (outside the repo) with its caches")
    lp.add_argument("--gold", default=str(Path("~/physionet/deid-1.1").expanduser()))
    args = ap.parse_args()
    {"chains": cmd_chains, "e8": cmd_e8, "e8-split": cmd_e8_split, "parse-counts": cmd_parse_counts,
     "id-lists-e8": cmd_id_lists_e8, "id-lists-physionet": cmd_id_lists_physionet}[args.cmd](args)


if __name__ == "__main__":
    main()
