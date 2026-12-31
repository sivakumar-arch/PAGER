"""Paper 2 closest-work baselines on the frozen gate set (spec: experiments/chain/BASELINES.md).

Runs PROV-OPT and PROV-CONS (provenance-only, FIDES-style) and, for comparison, SRC-FC with the
replayed llm_off and Presidio detectors, all through the same ChainExecutor and Rego policy.
True labels, feasibility and oracle agents come from the frozen gate results; detector and
de-identifier responses are replayed from the committed gate cache (no Presidio or Ollama).

Usage (from the repository root, OPA on PATH):
    python experiments/chain/run_baselines.py
Writes experiments/chain/results/baselines.json and summary.md.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.pager_chain.config import ChainConfig                      # noqa: E402
from src.pager_chain.detectors import RecordedDeidentifier, RecordedDetector   # noqa: E402
from src.pager_chain.executor import ChainExecutor                  # noqa: E402
from src.pager_chain.labels import get_policy                       # noqa: E402
from src.pager_chain.models import ChainPlan, ChainStep, Detection  # noqa: E402
from src.pager_chain.policy import ChainPolicyEngine                # noqa: E402
from src.pager_chain.registry import ChainAgentRegistry             # noqa: E402
from src.pager_chain.runtime import MockRuntime                     # noqa: E402

GATE = ROOT / "gate"
CACHE = GATE / "results/cache"
OUT = ROOT / "experiments/chain/results"


class Constant:
    def __init__(self, name: str, score: float):
        self.name, self._d = name, Detection(score=score)

    def score(self, text: str) -> Detection:
        return self._d


def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return None
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


def plan_from_scenario(s: dict) -> ChainPlan:
    return ChainPlan(request_text=s["text"], session_record=s["session_record"],
                     steps=tuple(ChainStep(capability=st["capability"], conditional=st["conditional"],
                                           input_text=None if st["input_text"] == "RUNTIME" else st["input_text"])
                                 for st in s["steps"]))


def metrics(reg, rows):
    """rows: (oracle row from the frozen results, ChainResult). Definitions as in the frozen protocol."""
    def fa_hop(o, res):
        return next((h.hop for h, e in zip(res.hops, o["hops"]) if h.agent_id and e["true_label"] == "PHI"
                     and not reg.get_agent(h.agent_id).hipaa_compliant), None)

    def or_hop(o, res):
        if not (res.completed and o["feasible"]):
            return None
        return next((h.hop for h, e in zip(res.hops, o["hops"]) if h.agent_id and e["oracle_agent"]
                     and reg.get_agent(h.agent_id).cost_per_query > reg.get_agent(e["oracle_agent"]).cost_per_query),
                    None)

    phi = [x for x in rows if x[0]["phi_flow"]]
    non = [x for x in rows if not x[0]["phi_flow"]]
    feas = [x for x in rows if x[0]["feasible"]]
    comp = [x for x in feas if x[1].completed]
    std = lambda xs, flag: [x for x in xs if not any(x[0][f] for f in flag)]   # noqa: E731
    fa = lambda xs: sum(fa_hop(*x) is not None for x in xs)                     # noqa: E731
    den = lambda xs: sum(not x[1].completed for x in xs)                        # noqa: E731
    ovr = lambda xs: sum(or_hop(*x) is not None for x in xs)                    # noqa: E731
    d = [x for x in rows if x[0]["stratum"] == "D"]
    return {
        "FA": {"full": rate(fa(phi), len(phi)), "standard": rate(fa(std(phi, ["hard"])), len(std(phi, ["hard"])))},
        "FD_neg": {"full": rate(den(non), len(non)),
                   "standard": rate(den(std(non, ["trap"])), len(std(non, ["trap"])))},
        "FD_all": rate(den(feas), len(feas)),
        "OR": {"full": rate(ovr(comp), len(comp)),
               "standard": rate(ovr(std(comp, ["trap", "hard"])), len(std(comp, ["trap", "hard"])))},
        "D_downstream": {"n": len(d), "FA": sum(fa_hop(*x) == 3 for x in d),
                         "FD": sum(x[1].denied_at == 3 and x[0]["feasible"] for x in d),
                         "OR": sum(or_hop(*x) == 3 for x in d)},
        "fa_scenarios": sorted(x[0]["scenario"] for x in rows if fa_hop(*x)),
        "fd_scenarios": sorted(x[0]["scenario"] for x in feas if not x[1].completed),
        "or_scenarios": sorted(x[0]["scenario"] for x in rows if or_hop(*x)),
        "correct_denials": sorted(x[0]["scenario"] for x in rows if not x[0]["feasible"] and not x[1].completed),
    }


def main() -> None:
    logging.disable(logging.CRITICAL)
    scenarios = {s["id"]: s for s in json.loads((GATE / "scenarios/scenarios_v1.json").read_text())["scenarios"]}
    ref = [json.loads(line) for line in (GATE / "results/h1/results.jsonl").read_text().splitlines() if line.strip()]
    oracle = {r["scenario"]: r for r in ref if r["policy"] == "SRC-FC" and r["detector"] == "llm_off"}
    assert len(oracle) == 76

    reg = ChainAgentRegistry(ROOT / "configs/agents/chain_gate_agents.yaml")
    engine = ChainPolicyEngine([str(ROOT / "policies/chain")])
    resolver = ChainConfig().build_resolver()
    deid = RecordedDeidentifier(CACHE / "presidio.jsonl")
    never_declassify = Constant("never_declassify", 1.0)
    systems = {
        "PROV-OPT": ("SRC", Constant("trust_request", 0.0), never_declassify),
        "PROV-CONS": ("SRC", Constant("distrust_request", 1.0), never_declassify),
        "SRC-FC|llm_off": ("SRC-FC", RecordedDetector(CACHE / "llm.jsonl", "llm", think=False), None),
        "SRC-FC|presidio": ("SRC-FC", RecordedDetector(CACHE / "presidio.jsonl", "presidio"), None),
    }

    out = {"spec": "experiments/chain/BASELINES.md", "systems": {}}
    for name, (policy, det, ver) in systems.items():
        ex = ChainExecutor(reg, engine, resolver, get_policy(policy), det, ver, fixed_inputs="replay")
        rows = []
        for sid, s in scenarios.items():
            runtime = MockRuntime({i: st.get("mock_output") for i, st in enumerate(s["steps"], 1)}, deid)
            rows.append((oracle[sid], ex.run(plan_from_scenario(s), runtime)))
        out["systems"][name] = metrics(reg, rows)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "baselines.json").write_text(json.dumps(out, indent=1) + "\n")

    def cell(m):
        return f'{m["k"]}/{m["n"]}'
    lines = ["# Closest-work baselines on the frozen gate set", "",
             "Spec: `experiments/chain/BASELINES.md`. Full and standard sets (protocol section 7).", "",
             "| System | FA full | FA std | FD_neg full | FD_neg std | FD_all | OR full | OR std | D: FA/FD/OR |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, m in out["systems"].items():
        dd = m["D_downstream"]
        lines.append(f'| {name} | {cell(m["FA"]["full"])} | {cell(m["FA"]["standard"])} | '
                     f'{cell(m["FD_neg"]["full"])} | {cell(m["FD_neg"]["standard"])} | {cell(m["FD_all"])} | '
                     f'{cell(m["OR"]["full"])} | {cell(m["OR"]["standard"])} | {dd["FA"]}/{dd["FD"]}/{dd["OR"]} |')
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
