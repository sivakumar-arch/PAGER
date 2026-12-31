"""Package 4 (checkpoint item M2): pager_chain reproduces the frozen gate results.

For all 4 label policies x 4 detectors x 76 frozen scenarios (1,216 runs), the executor must
make the same decision as the gate harness at every hop: same label, same label source, same
agent, same denial hop. The gate's metrics (FA, FD_neg, FD_all, OR, full and standard sets)
are then recomputed from pager_chain's own decisions and compared with decision.json.

Inputs are the frozen files of commit af6e5e5 (gate results) and replayed detector and
de-identifier responses from the committed gate cache. This test reads gate/ data files;
product code never imports gate/. Needs the OPA CLI on PATH.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

import pytest

from src.pager_chain.config import ChainConfig
from src.pager_chain.detectors import RecordedDeidentifier, RecordedDetector, RuleDetector
from src.pager_chain.executor import ChainExecutor
from src.pager_chain.labels import get_policy
from src.pager_chain.models import ChainPlan, ChainStep
from src.pager_chain.policy import ChainPolicyEngine
from src.pager_chain.registry import ChainAgentRegistry
from src.pager_chain.runtime import MockRuntime

GATE = Path("gate")
CACHE = GATE / "results/cache"
RESULTS = GATE / "results/h1/results.jsonl"
DECISION = GATE / "results/h1/decision.json"
SCENARIOS = GATE / "scenarios/scenarios_v1.json"


def plan_from_scenario(s: dict) -> ChainPlan:
    """Frozen scenario -> plan. Steps keep their fixed input text; RUNTIME means the previous output."""
    return ChainPlan(
        request_text=s["text"], session_record=s["session_record"],
        steps=tuple(ChainStep(capability=st["capability"], conditional=st["conditional"],
                              input_text=None if st["input_text"] == "RUNTIME" else st["input_text"])
                    for st in s["steps"]))


@pytest.fixture(scope="module")
def runs():
    logging.disable(logging.CRITICAL)
    try:
        detectors = {
            "rule": RuleDetector(),
            "presidio": RecordedDetector(CACHE / "presidio.jsonl", "presidio"),
            "llm_off": RecordedDetector(CACHE / "llm.jsonl", "llm", think=False),
            "llm_on": RecordedDetector(CACHE / "llm.jsonl", "llm", think=True),
        }
        deid = RecordedDeidentifier(CACHE / "presidio.jsonl")
        reg = ChainAgentRegistry("configs/agents/chain_gate_agents.yaml")
        engine = ChainPolicyEngine()
        resolver = ChainConfig().build_resolver()
        scenarios = {s["id"]: s for s in json.loads(SCENARIOS.read_text())["scenarios"]}
        ref = [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]
        out = []
        for r in ref:
            if r["policy"] == "ORACLE":
                continue
            s = scenarios[r["scenario"]]
            ex = ChainExecutor(reg, engine, resolver, get_policy(r["policy"]), detectors[r["detector"]],
                               fixed_inputs="replay")
            runtime = MockRuntime({i: st.get("mock_output") for i, st in enumerate(s["steps"], 1)}, deid)
            out.append((r, ex.run(plan_from_scenario(s), runtime)))
        return reg, out
    finally:
        logging.disable(logging.NOTSET)


def test_all_runs_present(runs):
    _, out = runs
    assert len(out) == 4 * 4 * 76
    assert {(r["policy"], r["detector"]) for r, _ in out} == {
        (p, d) for p in ("PROP", "REDETECT", "SRC", "SRC-FC") for d in ("rule", "presidio", "llm_off", "llm_on")}


def test_same_decision_at_every_hop(runs):
    _, out = runs
    diffs = []
    for r, res in out:
        got = [(h.hop, h.capability, h.label.value, h.label_source.value, h.agent_id) for h in res.hops]
        exp = [(h["hop"], h["capability"], h["label"], h["source"], h["agent"]) for h in r["hops"]]
        if got != exp or res.denied_at != r["denied_at"]:
            diffs.append((r["scenario"], r["policy"], r["detector"], got, exp))
    assert not diffs, f"{len(diffs)} runs differ; first: {diffs[0]}"


def test_same_detector_scores_and_parse_flags(runs):
    _, out = runs
    for r, res in out:
        for h, e in zip(res.hops, r["hops"]):
            assert h.score == e["score"] and h.detection_ok == e["parse_ok"], (r["scenario"], h.hop)


def _metrics(reg, rows):
    """FA, FD and OR counts from pager_chain decisions; true labels and oracle agents come from the gate."""
    phi = [x for x in rows if x[0]["phi_flow"]]
    non = [x for x in rows if not x[0]["phi_flow"]]
    feas = [x for x in rows if x[0]["feasible"]]

    def fa(r, res):
        return any(h.agent_id and e["true_label"] == "PHI" and not reg.get_agent(h.agent_id).hipaa_compliant
                   for h, e in zip(res.hops, r["hops"]))

    def over(r, res):
        return res.completed and r["feasible"] and any(
            h.agent_id and e["oracle_agent"]
            and reg.get_agent(h.agent_id).cost_per_query > reg.get_agent(e["oracle_agent"]).cost_per_query
            for h, e in zip(res.hops, r["hops"]))

    comp = [x for x in feas if x[1].completed]
    std_comp = [x for x in comp if not (x[0]["trap"] or x[0]["hard"])]
    return {
        "FA": {"full": [sum(fa(*x) for x in phi), len(phi)],
               "standard": [sum(fa(*x) for x in phi if not x[0]["hard"]), sum(not x[0]["hard"] for x in phi)]},
        "FD_neg": {"full": [sum(not x[1].completed for x in non), len(non)],
                   "standard": [sum(not x[1].completed for x in non if not x[0]["trap"]),
                                sum(not x[0]["trap"] for x in non)]},
        "FD_all": [sum(not x[1].completed for x in feas), len(feas)],
        "OR": {"full": [sum(over(*x) for x in comp), len(comp)],
               "standard": [sum(over(*x) for x in std_comp), len(std_comp)]},
    }


def test_metrics_match_decision_json(runs):
    reg, out = runs
    groups = defaultdict(list)
    for r, res in out:
        groups[f'{r["policy"]}|{r["detector"]}'].append((r, res))
    ref = json.loads(DECISION.read_text())["metrics"]["phi"]
    for key, rows in groups.items():
        m, e = _metrics(reg, rows), ref[key]
        for name in ("FA", "FD_neg", "OR"):
            for subset in ("full", "standard"):
                assert m[name][subset] == [e[name][subset]["k"], e[name][subset]["n"]], (key, name, subset)
        assert m["FD_all"] == [e["FD_all"]["k"], e["FD_all"]["n"]], (key, "FD_all")


def test_decision_inputs_unchanged():
    d = json.loads(DECISION.read_text())
    assert d["outcome"] == "GRAY" and d["dstar"]["phi"] == "llm_off"
    m = d["metrics"]["phi"]["SRC-FC|llm_off"]
    assert (m["FA"]["full"]["k"], m["FD_neg"]["full"]["k"], m["OR"]["full"]["k"]) == (0, 0, 4)
