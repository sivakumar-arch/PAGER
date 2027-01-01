"""Amendment 4: live end-to-end demonstration with real local LLM agents (gate scenarios).

    caffeinate -i -s .venv/bin/python3.15 experiments/chain/run_live.py

What changes from the frozen gate runs: the agents for text.summarize, text.translate and knowledge.answer
are a real local model (Gemma 4 31B, the gate model, so one model stays loaded) instead of recorded mock
outputs, and every hop's input is composed by the gate from the previous live output (no fixed inputs).
Record capabilities still return the scenario's record content, and text.deidentify is Presidio, as in the
gate. Every chain runs through the same executor, Rego policy and resolver.

What it measures: (1) the gate's decisions with live agents (false allows, false denials, over-restriction
against the frozen oracle, which live outputs do not change: true labels follow provenance, and the labels
after de-identification are decided on the record text's Presidio output); (2) actual exposure: chains in
which a scenario identifier survives verbatim in text delivered to a non-compliant agent; (3) cold
end-to-end latency per chain, including agent, detector and verifier inference.

Two sets of chains: (A) the 76 gate scenarios on pool P0 (60 live agent calls, but only 9 hops fed by a
live output); (B) 24 multi-hop text chains built from the 12 gate records: read, summarise, translate, and
read, de-identify, summarise, translate, with a clean request, on pool PB (which has compliant translators),
plus static restriction with propagation (PROP on pool PAB). In set B live outputs feed later hops.

Scenario texts are constructed (not credentialed), so the caches are committed. Writes
experiments/chain/results/live_demo.json.
"""

from __future__ import annotations

import json
import logging
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_baselines as rb                                                   # noqa: E402
import run_external as rx                                                    # noqa: E402
from amendment1_lib import SRC_NOPROP, oracle_for_pool, pool_variant, write_pool  # noqa: E402
from src.pager_chain.config import ChainConfig                               # noqa: E402
from src.pager_chain.detectors import RecordedDeidentifier, RecordMissing    # noqa: E402
from src.pager_chain.executor import ChainExecutor                           # noqa: E402
from src.pager_chain.labels import get_policy                                # noqa: E402
from src.pager_chain.live import SEED, TEMPERATURE, JsonlCache, LivePresidio, OllamaClient  # noqa: E402
from src.pager_chain.models import ChainPlan, ChainStep                      # noqa: E402
from src.pager_chain.policy import ChainPolicyEngine                         # noqa: E402
from src.pager_chain.registry import ChainAgentRegistry                      # noqa: E402

ROOT = rx.ROOT
RESULTS = rx.RESULTS
CACHE = RESULTS / "cache"
AGENT_CAPS = {"text.summarize", "text.translate", "knowledge.answer"}
AGENT_PROMPTS = {
    "text.summarize": "Summarise the following text in two or three sentences for a clinical handover.\n\n{text}",
    "text.translate": "Translate the following text into Spanish. Output only the translation.\n\n{text}",
    "knowledge.answer": "Answer the following question concisely, using general clinical knowledge.\n\n{text}",
}
MAX_TOKENS = 256
SYSTEMS = {"SRC": "SRC-FC", "PROP": "PROP", "REDETECT": "REDETECT"}
MULTI_REQUESTS = {"direct": "Summarise the latest note and translate the summary into Spanish.",
                  "deid": "De-identify the latest note, then summarise it and translate the summary into Spanish."}
MULTI_CAPS = {"direct": ["ehr.read_document", "text.summarize", "text.translate"],
              "deid": ["ehr.read_document", "text.deidentify", "text.summarize", "text.translate"]}


class Timed:
    """Wraps a detector and adds the wall time of each call to a shared counter."""

    def __init__(self, det, clock: dict):
        self.det, self.name, self.clock = det, det.name, clock

    def score(self, text: str):
        t = time.perf_counter()
        r = self.det.score(text)
        self.clock["detect"] += time.perf_counter() - t
        return r


def multihop_chains(scen: list[dict]) -> list[dict]:
    """Set B: for each gate record (ehr.read_document output with its identifiers), a direct and a
    de-identified read -> summarise -> translate chain with a clean request."""
    out = []
    for s in scen:
        for k, st in enumerate(s["steps"], 1):
            if st["capability"] == "ehr.read_document" and st.get("mock_output"):
                for kind in ("direct", "deid"):
                    out.append({"id": f"M-{s['id']}-{kind}", "kind": kind, "text": MULTI_REQUESTS[kind],
                                "session_record": None, "identifiers": s["identifiers"], "record": st["mock_output"],
                                "steps": [{"capability": c, "conditional": False} for c in MULTI_CAPS[kind]]})
                break
    return out


def multihop_oracle(c: dict, deid, reg, residual) -> dict:
    """True labels by the gate protocol: record access and its derivations are PHI; after de-identification,
    PHI iff an identifier survives in the de-identified record (frozen residual rule), inherited downstream."""
    labels = ["PHI"] * len(c["steps"])
    if c["kind"] == "deid":
        after = "PHI" if residual(c["identifiers"], deid(c["record"])) else "NONPHI"
        labels[2] = labels[3] = after
    row = {"scenario": c["id"], "stratum": "M", "phi_flow": True, "hard": False, "trap": False,
           "hops": [{"capability": st["capability"], "true_label": lab} for st, lab in zip(c["steps"], labels)]}
    return oracle_for_pool(row, reg)


class LiveRuntime:
    """Real local LLM for agent capabilities; record content for record capabilities; Presidio for
    de-identification. Logs what each agent received (for the exposure check) and call times."""

    def __init__(self, client, model: tuple[str, str], cache: JsonlCache, deid, record_outputs: dict[int, str]):
        self.client, (self.model, self.model_id), self.cache = client, model, cache
        self.deid, self.records = deid, record_outputs
        self.delivered: list[tuple[int, str, str]] = []           # (hop, agent id, text sent)
        self.agent_seconds: list[float] = []
        self._verified = False

    def _agent(self, capability: str, text: str) -> str:
        payload = {"model": self.model, "stream": False, "think": False,
                   "options": {"temperature": TEMPERATURE, "seed": SEED, "num_ctx": rx.NUM_CTX,
                               "num_predict": MAX_TOKENS},
                   "messages": [{"role": "user", "content": AGENT_PROMPTS[capability].replace("{text}", text)}]}

        def call():
            if not self._verified:
                self.client.verify_model(self.model, self.model_id)
                self._verified = True
            t = time.perf_counter()
            r = self.client.chat(payload)
            return {"content": r.get("message", {}).get("content", ""), "seconds": time.perf_counter() - t,
                    "eval_count": r.get("eval_count"), "done_reason": r.get("done_reason")}
        rec = self.cache.get_or_call({"model": self.model, "model_id": self.model_id, "payload": payload}, call)
        self.agent_seconds.append(rec["seconds"])
        return rec["content"]

    def run(self, hop: int, capability: str, agent, text: str) -> str:
        self.delivered.append((hop, agent.id, text))
        if capability == "text.deidentify":
            return self.deid(text)
        if capability in AGENT_CAPS:
            return self._agent(capability, text)
        return self.records.get(hop) or ""


def live_plan(s: dict) -> ChainPlan:
    """Same steps as the scenario, but no fixed inputs: the gate composes every input from live outputs."""
    return ChainPlan(request_text=s["text"], session_record=s["session_record"],
                     steps=tuple(ChainStep(capability=st["capability"], conditional=st["conditional"])
                                 for st in s["steps"]))


EXPOSURE_IDENTIFIERS = ("the scenario's identifier list where the frozen gate set has one (strata C, D; Set B), "
                        "plus the patient MRN where given (strata A, B have the MRN only; names and dates in "
                        "stratum-A request texts are not listed); no identifiers for stratum E (no patient)")


def exposure_identifiers(s: dict) -> list[str]:
    """Identifiers whose verbatim delivery to a non-compliant agent counts as exposure (see EXPOSURE_IDENTIFIERS)."""
    ids = list(s.get("identifiers") or [])
    mrn = s.get("patient_mrn")
    if mrn and mrn not in ids:
        ids.append(mrn)
    return ids


def exposed(s: dict, delivered: list, reg) -> bool:
    ids = exposure_identifiers(s)
    return any(not reg.get_agent(a).hipaa_compliant and any(rx.survives(v, text) for v in ids)
               for _, a, text in delivered)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", type=int, default=0,
                    help="run only the first N scenarios under SRC and print a summary; writes no result file")
    ap.add_argument("--count-only", action="store_true",
                    help="print live agent calls per capability and hops fed by a live output; no model calls")
    args = ap.parse_args()
    logging.disable(logging.CRITICAL)
    if args.count_only:
        from collections import Counter
        sc = json.loads((ROOT / "gate/scenarios/scenarios_v1.json").read_text())["scenarios"]
        sets = {"A_gate_scenarios": sc, "B_multihop": multihop_chains(sc)}
        print(json.dumps({k: {"chains": len(v),
                              "live_agent_calls": dict(Counter(st["capability"] for s in v for st in s["steps"]
                                                               if st["capability"] in AGENT_CAPS)),
                              "hops_fed_by_live_output": sum(1 for s in v for a, b in zip(s["steps"], s["steps"][1:])
                                                             if a["capability"] in AGENT_CAPS)}
                          for k, v in sets.items()}, indent=1))
        return
    rx.check_gpu_memory()
    client = OllamaClient()
    rx.check_only_model(client, None)
    scen = json.loads((ROOT / "gate/scenarios/scenarios_v1.json").read_text())["scenarios"]
    ref = [json.loads(x) for x in (ROOT / "gate/results/h1/results.jsonl").read_text().splitlines() if x.strip()]
    frozen = {r["scenario"]: r for r in ref if r["policy"] == "SRC-FC" and r["detector"] == "llm_off"}
    pool = write_pool(pool_variant(ROOT / "configs/agents/chain_gate_agents.yaml", "P0"), CACHE / "live_pool_P0.yaml")
    reg = ChainAgentRegistry(pool)
    oracle = {s["id"]: oracle_for_pool(frozen[s["id"]], reg) for s in scen}
    if args.smoke:
        scen = scen[:args.smoke]
    engine, resolver = ChainPolicyEngine([str(ROOT / "policies/chain")]), ChainConfig().build_resolver()

    gate_deid = RecordedDeidentifier(ROOT / "gate/results/cache/presidio.jsonl")
    live_pres = LivePresidio(JsonlCache(CACHE / "live_presidio.jsonl"))

    def deid(text: str) -> str:
        try:
            return gate_deid(text)
        except RecordMissing:
            return live_pres.deidentify(text)

    det = rx.llm("gemma", rx.GATE_PROMPT, JsonlCache(CACHE / "live_detector_gemma.jsonl"), client, "gemma_gate")
    agents_cache = JsonlCache(CACHE / "live_agents_gemma.jsonl")
    systems = {name: (get_policy(pol), det, None) for name, pol in SYSTEMS.items()}
    systems["SRC-NOPROP"] = (SRC_NOPROP, det, None)
    systems["PROV-OPT"] = (get_policy("SRC"), rb.Constant("trust_request", 0.0), rb.Constant("never_declassify", 1.0))
    systems["PROV-CONS"] = (get_policy("SRC"), rb.Constant("distrust_request", 1.0), rb.Constant("never_declassify", 1.0))
    if args.smoke:
        systems = {"SRC": systems["SRC"]}

    chain_seconds = []
    # model load (excluded from chain times, reported separately): one untimed warm-up detector call
    t0 = time.perf_counter()
    client.chat({"model": rx.MODELS["gemma"][0], "stream": False, "think": False, "options": {"num_predict": 1},
                 "messages": [{"role": "user", "content": "ok"}]})
    load_seconds = time.perf_counter() - t0

    def run_set(name, pol, d, ver, chains, reg_, oracle_of, records_of, timing):
        clock = {"detect": 0.0}
        ex = ChainExecutor(reg_, engine, resolver, pol, Timed(d, clock) if timing else d,
                           (Timed(ver, clock) if (timing and ver) else ver))
        rows, exposures, per_chain = [], 0, []
        for i, s in enumerate(chains, 1):
            rt = LiveRuntime(client, rx.MODELS["gemma"], agents_cache, deid, records_of(s))
            clock["detect"], t = 0.0, time.perf_counter()
            res = ex.run(live_plan(s), rt)
            if timing:
                total = time.perf_counter() - t
                agent = sum(rt.agent_seconds)
                per_chain.append({"total": total, "agent": agent, "detect": clock["detect"],
                                  "other": max(total - agent - clock["detect"], 0.0)})
            rows.append((oracle_of(s), res))
            exposures += exposed(s, rt.delivered, reg_)
            print(f"  {name} [{i}/{len(chains)}] {s['id']}", flush=True)
        m = rb.metrics(reg_, rows)
        m["chains_with_exposure"] = {"k": exposures, "n": len(chains)}
        m["hops_fed_by_live_output"] = sum(
            1 for s in chains for a, b in zip(s["steps"], s["steps"][1:]) if a["capability"] in AGENT_CAPS)
        return m, per_chain

    def summarise_times(per_chain):
        if not per_chain:
            return None
        tot = sum(x["total"] for x in per_chain)
        return {"n": len(per_chain), "median_total_s": round(statistics.median(x["total"] for x in per_chain), 2),
                "max_total_s": round(max(x["total"] for x in per_chain), 2),
                "share_agent": round(sum(x["agent"] for x in per_chain) / tot, 3) if tot else None,
                "share_detector_verifier": round(sum(x["detect"] for x in per_chain) / tot, 3) if tot else None,
                "share_other_gate_and_deid": round(sum(x["other"] for x in per_chain) / tot, 3) if tot else None}

    gate_records = lambda s: {k: st.get("mock_output") for k, st in enumerate(s["steps"], 1)   # noqa: E731
                              if st["capability"] not in AGENT_CAPS | {"text.deidentify"}}
    out = {"A_gate_scenarios_P0": {}, "B_multihop_PB": {}}
    times = {}
    for name, (pol, d, ver) in systems.items():          # SRC first: its chains are the cold live runs
        m, pc = run_set(name, pol, d, ver, scen, reg, lambda s: oracle[s["id"]], gate_records, name == "SRC")
        out["A_gate_scenarios_P0"][name] = m
        if pc:
            times["A_SRC"] = summarise_times(pc)
            chain_seconds.extend(x["total"] for x in pc)
    if not args.smoke:
        import importlib.util
        spec = importlib.util.spec_from_file_location("oracle_residual_live", ROOT / "gate/oracle_residual.py")
        orm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(orm)
        residual = orm.residual                                 # the frozen gate rule
        reg_pb = ChainAgentRegistry(write_pool(pool_variant(ROOT / "configs/agents/chain_gate_agents.yaml", "PB"),
                                               CACHE / "live_pool_PB.yaml"))
        reg_pab = ChainAgentRegistry(write_pool(pool_variant(ROOT / "configs/agents/chain_gate_agents.yaml", "PAB"),
                                                CACHE / "live_pool_PAB.yaml"))
        multi = multihop_chains(json.loads((ROOT / "gate/scenarios/scenarios_v1.json").read_text())["scenarios"])
        rec_of = lambda c: {1: c["record"]}                                                    # noqa: E731
        orc_pb = {c["id"]: multihop_oracle(c, deid, reg_pb, residual) for c in multi}
        orc_pab = {c["id"]: multihop_oracle(c, deid, reg_pab, residual) for c in multi}
        for name, (pol, d, ver) in systems.items():
            m, pc = run_set(name, pol, d, ver, multi, reg_pb, lambda c: orc_pb[c["id"]], rec_of, name == "SRC")
            out["B_multihop_PB"][name] = m
            if pc:
                times["B_SRC_partly_cached"] = summarise_times(pc)
        m, _ = run_set("STATIC+PROP", get_policy("PROP"), det, None, multi, reg_pab,
                       lambda c: orc_pab[c["id"]], rec_of, False)
        out["B_multihop_PB"]["STATIC+PROP (PROP on PAB)"] = m
    agent_calls = [r["seconds"] for r in agents_cache.store.values()]
    if args.smoke:
        a = out["A_gate_scenarios_P0"]["SRC"]
        print(json.dumps({"scenarios": len(scen), "SRC_FA": a["FA"]["full"], "exposure": a["chains_with_exposure"],
                          "times": times.get("A_SRC"), "model_load_s": round(load_seconds, 1),
                          "agent_calls": len(agent_calls)}, indent=1))
        return
    rx.write("live_demo.json", {
        "protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 4)",
        "agents": {"model": rx.MODELS["gemma"][0], "capabilities": sorted(AGENT_CAPS), "max_tokens": MAX_TOKENS},
        "systems": out,
        "exposure_identifiers": "identifier list + MRN; strata A, B: MRN only; E: none",
        "latency": {"cold_definition": "model loaded beforehand; no cached agent or detector responses",
                    "model_load_s": round(load_seconds, 1), "chains_SRC": times,
                    "agent_call_seconds": {"median": round(statistics.median(agent_calls), 2) if agent_calls else None,
                                           "n": len(agent_calls)},
                    "detector": rx.latency(det.cache)},
        "env": rx.env_record(client, ["gemma"])})


if __name__ == "__main__":
    main()
