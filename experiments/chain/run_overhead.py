"""Amendment 1, E4: gate overhead and scaling (no LLM; real OPA CLI). Run from the repository root:

    .venv/bin/python3.15 experiments/chain/run_overhead.py

(a) Gate set: per-hop time of labelling, policy evaluation and resolution for SRC-FC on the 76 frozen
    scenarios, with a cold and a warm decision cache (detector responses replayed, so LLM time is excluded;
    LLM latency is reported separately from the response caches).
(b) Synthetic scaling: a read hop (declared PHI) followed by L-1 summarise hops, over N summarise agents
    (half compliant), measuring chain time with no decision cache, a cold cache and a warm cache.
Results are machine-specific and reported with the machine description. Writes
experiments/chain/results/overhead.json.
"""

from __future__ import annotations

import json
import logging
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_external as rx                                           # noqa: E402
from src.pager_chain.config import ChainConfig                      # noqa: E402
from src.pager_chain.executor import ChainExecutor                  # noqa: E402
from src.pager_chain.labels import get_policy                       # noqa: E402
from src.pager_chain.models import ChainPlan, ChainStep, Detection  # noqa: E402
from src.pager_chain.policy import ChainPolicyEngine                # noqa: E402
from src.pager_chain.registry import ChainAgentRegistry             # noqa: E402
from src.pager_chain.runtime import MockRuntime                     # noqa: E402

ROOT = rx.ROOT
REPS = 3
NOCACHE = {"N": (10, 25, 50), "L": (1, 5, 10)}
COLD = {"N": (10, 50, 100), "L": (1, 5, 10)}
WARM = {"N": (10, 100, 1000), "L": (1, 5, 10, 20)}


class NoCacheEngine(ChainPolicyEngine):
    """Every (hop, agent) pair evaluated by the OPA CLI, as Paper 1 does."""

    def _run_opa_eval(self, opa_input, rego_content, policy_name):
        self.opa_calls += 1
        return super(ChainPolicyEngine, self)._run_opa_eval(opa_input, rego_content, policy_name)


class TimedEngine:
    """Wraps an engine to time evaluate_hop calls."""

    def __init__(self, engine):
        self.engine, self.times = engine, []

    def evaluate_hop(self, hop, agents):
        t = time.perf_counter()
        r = self.engine.evaluate_hop(hop, agents)
        self.times.append(time.perf_counter() - t)
        return r


class TimedDetector:
    def __init__(self, det):
        self.det, self.name, self.times = det, det.name, []

    def score(self, text):
        t = time.perf_counter()
        d = self.det.score(text)
        self.times.append(time.perf_counter() - t)
        return d


class Const:
    def __init__(self, s):
        self.name, self._d = f"const{s}", Detection(score=s)

    def score(self, text):
        return self._d


def ms(xs):
    return {"median_ms": round(statistics.median(xs) * 1000, 3), "p90_ms": round(sorted(xs)[int(0.9 * (len(xs) - 1))] * 1000, 3),
            "n": len(xs)} if xs else None


def gate_set() -> dict:
    import run_baselines as rb
    from src.pager_chain.detectors import RecordedDeidentifier, RecordedDetector
    cache = ROOT / "gate/results/cache"
    scen = json.loads((ROOT / "gate/scenarios/scenarios_v1.json").read_text())["scenarios"]
    reg = ChainAgentRegistry(ROOT / "configs/agents/chain_gate_agents.yaml")
    deid = RecordedDeidentifier(cache / "presidio.jsonl")
    out = {}
    for mode in ("cold", "warm"):
        engine = ChainPolicyEngine([str(ROOT / "policies/chain")])
        if mode == "warm":                                   # fill the decision cache first
            ex = ChainExecutor(reg, engine, ChainConfig().build_resolver(), get_policy("SRC-FC"),
                               RecordedDetector(cache / "llm.jsonl", "llm", think=False), fixed_inputs="replay")
            for s in scen:
                ex.run(rb.plan_from_scenario(s), MockRuntime({}, deid))
        calls_before = engine.opa_calls
        timed, det = TimedEngine(engine), TimedDetector(RecordedDetector(cache / "llm.jsonl", "llm", think=False))
        ex = ChainExecutor(reg, timed, ChainConfig().build_resolver(), get_policy("SRC-FC"), det,
                           fixed_inputs="replay")
        hop_times, chains = [], []
        for s in scen:
            t = time.perf_counter()
            res = ex.run(rb.plan_from_scenario(s), MockRuntime({i: st.get("mock_output") for i, st in
                                                               enumerate(s["steps"], 1)}, deid))
            el = time.perf_counter() - t
            chains.append(el)
            hop_times.extend([el / max(1, len(res.hops))] * len(res.hops))
        out[mode] = {"policy_eval": ms(timed.times), "label_replay": ms(det.times), "per_hop_total": ms(hop_times),
                     "per_chain_total": ms(chains), "opa_cli_calls": engine.opa_calls - calls_before}
    return out


def synthetic_config(n: int) -> dict:
    agents = [{"id": "reader", "name": "Reader", "capabilities": ["ehr.read_document"], "hipaa_compliant": True,
               "gdpr_compliant": False, "authorized_roles": [], "data_access_level": 2, "cost_per_query": 0.05,
               "avg_latency_ms": 100.0, "quality_score": 0.8, "endpoint": "mock://reader", "max_concurrent": 100}]
    for i in range(n):
        agents.append({"id": f"summ_{i:04d}", "name": f"Summ {i}", "capabilities": ["text.summarize"],
                       "hipaa_compliant": i % 2 == 0, "gdpr_compliant": False, "authorized_roles": [],
                       "data_access_level": 2, "cost_per_query": round(0.01 + 0.0001 * i, 6), "avg_latency_ms": 100.0,
                       "quality_score": 0.8, "endpoint": f"mock://summ_{i}", "max_concurrent": 100})
    return {"capabilities": {"ehr.read_document": {"record_access": "read"},
                             "text.summarize": {"record_access": "none"}}, "agents": agents}


def scaling() -> dict:
    import yaml
    out = {"nocache": [], "cold": [], "warm": []}
    with tempfile.TemporaryDirectory() as tmp:
        regs = {}
        for n in sorted(set(NOCACHE["N"]) | set(COLD["N"]) | set(WARM["N"])):
            p = Path(tmp) / f"n{n}.yaml"
            p.write_text(yaml.safe_dump(synthetic_config(n), sort_keys=False))
            regs[n] = ChainAgentRegistry(p)

        def plan(L):
            return ChainPlan(request_text="Summarise the note", steps=tuple(
                [ChainStep(capability="ehr.read_document")] + [ChainStep(capability="text.summarize")] * (L - 1)))

        def run_once(engine, n, L):
            ex = ChainExecutor(regs[n], engine, ChainConfig().build_resolver(), get_policy("SRC-FC"), Const(0.0))
            t = time.perf_counter()
            ex.run(plan(L), MockRuntime({}, lambda x: x))
            return time.perf_counter() - t

        for mode, grid in (("nocache", NOCACHE), ("cold", COLD), ("warm", WARM)):
            for n in grid["N"]:
                for L in grid["L"]:
                    times, calls = [], []
                    for _ in range(1 if mode == "nocache" else REPS):
                        engine = (NoCacheEngine if mode == "nocache" else ChainPolicyEngine)([str(ROOT / "policies/chain")])
                        if mode == "warm":
                            run_once(engine, n, L)
                        before = engine.opa_calls
                        times.append(run_once(engine, n, L))
                        calls.append(engine.opa_calls - before)
                    out[mode].append({"agents": n, "hops": L, "median_s": round(statistics.median(times), 4),
                                      "opa_cli_calls": calls[0]})
                    print(f"  {mode} N={n} L={L}: {statistics.median(times):.3f} s", flush=True)
    return out


def main() -> None:
    logging.disable(logging.CRITICAL)
    machine = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()}
    try:
        import subprocess
        machine["opa"] = subprocess.run(["opa", "version"], capture_output=True, text=True).stdout.splitlines()[0]
    except Exception:  # noqa: BLE001
        machine["opa"] = None
    print("gate set ...", flush=True)
    g = gate_set()
    print("scaling ...", flush=True)
    rx.write("overhead.json", {"protocol": "experiments/chain/EXTERNAL_CHECKS.md (Amendment 1, E4)",
                               "machine": machine, "gate_set": g, "scaling": scaling()})


if __name__ == "__main__":
    main()
