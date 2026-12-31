"""External checks for Paper 2 (protocol: experiments/chain/EXTERNAL_CHECKS.md, frozen before any run).

Subcommands (run from the repository root, inside caffeinate for long runs):
  physionet  PhysioNet "Deidentified Medical Text": Presidio de-identification, then four verifiers
  asq        ASQ-PHI: entry-point detection by four detectors
  gate-qwen  the 76 frozen gate scenarios with Qwen3.6 as the detector (second model family)

Per-item records (every LLM and Presidio response) go to a working directory OUTSIDE the
repository; the script refuses to write them inside it. Only aggregate counts and rates are
written to experiments/chain/results/. Nothing prints note or query text.

Examples:
  caffeinate -i -s .venv/bin/python3.15 experiments/chain/run_external.py physionet \
      --data ~/physionet/physionet.org/files/deidentifiedmedicaltext/1.0 --work ~/physionet-work
  caffeinate -i -s .venv/bin/python3.15 experiments/chain/run_external.py asq \
      --data ~/asq-phi/data/synthetic_clinical_queries.txt --work ~/pager-work/asq
  caffeinate -i -s .venv/bin/python3.15 experiments/chain/run_external.py gate-qwen
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from external_data import load_asq, load_physionet, sample_notes            # noqa: E402
from src.pager_chain.live import (JsonlCache, LiveLLMDetector, LivePresidio,  # noqa: E402
                                  OllamaClient)

RESULTS = ROOT / "experiments/chain/results"
GATE_PROMPT = ROOT / "gate/prompts/phi_classifier.txt"
AWARE_PROMPT = ROOT / "experiments/chain/prompts/phi_verifier_marker_aware.txt"
MODELS = {"gemma": ("gemma4:31b-it-q8_0", "ac97b596ee1f"),
          "qwen": ("qwen3.6:27b-q8_0", "80152c7d70ac")}
NUM_CTX = 16384
THRESHOLDS = (0.2, 0.5)
MIN_WIRED_MB = 40960
ASQ_COUNTS = (1051, 832, 219)


def _load_residual():
    spec = importlib.util.spec_from_file_location("oracle_residual", ROOT / "gate/oracle_residual.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.survives


survives = _load_residual()


def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return None
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


# ---------------------------------------------------------------- preflight

def check_outside_repo(work: Path) -> Path:
    w = work.expanduser().resolve()
    if w == ROOT or ROOT in w.parents:
        sys.exit(f"STOP: working directory {w} is inside the repository; use a folder outside it.")
    w.mkdir(parents=True, exist_ok=True)
    return w


def check_gpu_memory() -> None:
    if platform.system() != "Darwin":
        return
    try:
        mb = int(subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True).stdout)
    except ValueError:
        mb = 0
    if mb < MIN_WIRED_MB:
        sys.exit(f"STOP: iogpu.wired_limit_mb is {mb}; run  sudo sysctl iogpu.wired_limit_mb={MIN_WIRED_MB}  first.")


def check_only_model(client: OllamaClient, allowed: str | None) -> None:
    other = [m for m in client.loaded_models() if m != allowed]
    if other:
        sys.exit(f"STOP: other models are loaded ({', '.join(other)}). Stop them first:\n"
                 "  ollama ps | awk 'NR>1 {print $1}' | xargs -n1 ollama stop")


def env_record(client: OllamaClient | None, models: list[str]) -> dict:
    from importlib import metadata
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if client:
        env["ollama"] = client.version()
        env["models"] = {k: {"tag": MODELS[k][0], "pinned_id": MODELS[k][1],
                             "digest": client.verify_model(*MODELS[k])[:12]} for k in models}
    for p in ("presidio-analyzer", "presidio-anonymizer", "spacy", "en_core_web_lg"):
        try:
            env[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            env[p] = None
    return env


class Progress:
    def __init__(self, label: str, total: int):
        self.label, self.total, self.t0, self.done = label, total, time.time(), 0

    def tick(self, live: bool) -> None:
        self.done += 1
        if self.done % 20 == 0 or self.done == self.total:
            el = time.time() - self.t0
            eta = el / self.done * (self.total - self.done)
            print(f"  {self.label}: {self.done}/{self.total}  elapsed {el/60:.1f} min  "
                  f"remaining about {eta/60:.0f} min", flush=True)


def llm(key: str, prompt: Path, cache: JsonlCache, client: OllamaClient, name: str) -> LiveLLMDetector:
    model, mid = MODELS[key]
    return LiveLLMDetector(name, client, model, mid, prompt.read_text(), cache, think=False, num_ctx=NUM_CTX)


def run_llm_phase(client, key, detectors, texts, label):
    """Run detectors that share one model, then unload it."""
    model = MODELS[key][0]
    check_only_model(client, model)
    client.verify_model(*MODELS[key])
    pr = Progress(label, len(texts) * len(detectors))
    for det in detectors:
        for t in texts:
            det.score(t)
            pr.tick(True)
    client.unload(model)


def latency(cache: JsonlCache) -> dict:
    secs = [a["total_duration_ns"] / 1e9 for r in cache.store.values() for a in r.get("attempts", [])
            if a.get("total_duration_ns")]
    trunc = sum(1 for r in cache.store.values() for a in r.get("attempts", []) if a.get("done_reason") not in (None, "stop"))
    return {"calls": len(secs), "median_s": round(statistics.median(secs), 2) if secs else None,
            "mean_s": round(statistics.mean(secs), 2) if secs else None, "not_stopped": trunc}


def guard_aggregate(obj, path="$") -> None:
    """Aggregates hold numbers and short fixed labels only; refuse any long string."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            guard_aggregate(k, path + ".key")
            guard_aggregate(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            guard_aggregate(v, f"{path}[{i}]")
    elif isinstance(obj, str) and len(obj) > 80:
        raise RuntimeError(f"refusing to write a long string into the aggregate at {path}")


def write(name: str, obj: dict) -> None:
    guard_aggregate(obj)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=1) + "\n")
    print(f"wrote {RESULTS / name}")


# ---------------------------------------------------------------- PhysioNet

def physionet_metrics(rows: list[dict], verifiers: list[str]) -> dict:
    """rows: per note {spans:[(cls,label,survived)], scores:{verifier:(score, ok)}}."""
    out = {}
    for analysis, classes in (("primary", {"patient"}), ("secondary", {"patient", "clinician", "facility"})):
        strata = []
        for r in rows:
            sp = [s for s in r["spans"] if s[0] in classes]
            strata.append("no_phi" if not sp else "leak" if any(s[2] for s in sp) else "redacted")
        a = {"notes": dict(Counter(strata)), "verifiers": {}}
        for v in verifiers:
            a["verifiers"][v] = {}
            for tau in THRESHOLDS:
                blocked = [r["scores"][v][0] >= tau for r in rows]
                def cnt(st, want_blocked):
                    idx = [i for i, s in enumerate(strata) if s == st]
                    return rate(sum(blocked[i] == want_blocked for i in idx), len(idx))
                m = {"leak_blocked": cnt("leak", True), "redacted_released": cnt("redacted", False),
                     "no_phi_released": cnt("no_phi", False),
                     "parse_failures": sum(not r["scores"][v][1] for r in rows)}
                lb, rr = m["leak_blocked"]["rate"], m["redacted_released"]["rate"]
                m["working"] = bool(lb is not None and rr is not None and lb >= 0.95 and rr >= 0.50)
                a["verifiers"][v][str(tau)] = m
        out[analysis] = a
    return out


def cmd_physionet(args) -> None:
    work = check_outside_repo(Path(args.work))
    check_gpu_memory()
    client = OllamaClient()
    check_only_model(client, None)
    notes = load_physionet(args.data)
    sample = sample_notes(notes)
    keys = [n.key for n in sample]
    (work / "sample_keys.json").write_text(json.dumps(keys))
    print(f"notes {len(notes)}; sample {len(sample)} ({sum(bool(n.spans) for n in sample)} with tags)", flush=True)

    pres = LivePresidio(JsonlCache(work / "presidio.jsonl", forbid_inside=ROOT))
    pr = Progress("presidio de-identify + verify", len(sample))
    outputs = {}
    for n in sample:
        outputs[n.key] = pres.deidentify(n.text)
        pres.score(outputs[n.key])
        pr.tick(True)
    texts = [outputs[k] for k in keys]

    caches = {name: JsonlCache(work / f"{name}.jsonl", forbid_inside=ROOT)
              for name in ("gemma_gate", "gemma_aware", "qwen_aware")}
    dets = {"gemma_gate": llm("gemma", GATE_PROMPT, caches["gemma_gate"], client, "gemma_gate"),
            "gemma_aware": llm("gemma", AWARE_PROMPT, caches["gemma_aware"], client, "gemma_aware"),
            "qwen_aware": llm("qwen", AWARE_PROMPT, caches["qwen_aware"], client, "qwen_aware")}
    run_llm_phase(client, "gemma", [dets["gemma_gate"], dets["gemma_aware"]], texts, "gemma verifiers")
    run_llm_phase(client, "qwen", [dets["qwen_aware"]], texts, "qwen verifier")

    excluded, rows = 0, []
    label_counts, label_survived = Counter(), Counter()
    for n in sample:
        o = outputs[n.key]
        spans = []
        for s in n.spans:
            if len(s.value) <= 1:
                excluded += 1
                continue
            sv = survives(s.value, o)
            spans.append((s.cls, s.label, sv))
            label_counts[s.label] += 1
            label_survived[s.label] += sv
        scores = {"presidio_self": (pres.score(o).score, True)}
        for name, d in dets.items():
            det = d.score(o)
            scores[name] = (det.score, det.ok)
        rows.append({"spans": spans, "scores": scores})

    verifiers = ["presidio_self", "gemma_gate", "gemma_aware", "qwen_aware"]
    agg = {"protocol": "experiments/chain/EXTERNAL_CHECKS.md", "dataset": "PhysioNet Deidentified Medical Text 1.0",
           "sample": {"notes": len(sample), "with_tags": sum(bool(n.spans) for n in sample),
                      "keys_sha256": hashlib.sha256(json.dumps(keys).encode()).hexdigest(),
                      "excluded_single_char_spans": excluded},
           "deidentifier_residual_by_label": {k: {"spans": label_counts[k], "survived": label_survived[k]}
                                              for k in sorted(label_counts)},
           "metrics": physionet_metrics(rows, verifiers),
           "latency": {k: latency(c) for k, c in caches.items()},
           "env": env_record(client, ["gemma", "qwen"])}
    write("physionet_aggregate.json", agg)


# ---------------------------------------------------------------- ASQ-PHI

def cmd_asq(args) -> None:
    work = check_outside_repo(Path(args.work))
    check_gpu_memory()
    client = OllamaClient()
    check_only_model(client, None)
    qs = load_asq(args.data)
    counts = (len(qs), sum(q.phi for q in qs), sum(not q.phi for q in qs))
    if counts != ASQ_COUNTS:
        sys.exit(f"STOP: ASQ-PHI counts {counts} differ from the published {ASQ_COUNTS}")
    texts = [q.text for q in qs]
    from src.pager_chain.detectors import RuleDetector
    pres = LivePresidio(JsonlCache(work / "presidio.jsonl", forbid_inside=ROOT))
    caches = {n: JsonlCache(work / f"{n}.jsonl", forbid_inside=ROOT) for n in ("gemma_gate", "qwen_gate")}
    dets = {"rule": RuleDetector(), "presidio": pres,
            "gemma_gate": llm("gemma", GATE_PROMPT, caches["gemma_gate"], client, "gemma_gate"),
            "qwen_gate": llm("qwen", GATE_PROMPT, caches["qwen_gate"], client, "qwen_gate")}
    pr = Progress("presidio", len(texts))
    for t in texts:
        pres.score(t)
        pr.tick(True)
    run_llm_phase(client, "gemma", [dets["gemma_gate"]], texts, "gemma")
    run_llm_phase(client, "qwen", [dets["qwen_gate"]], texts, "qwen")

    types = sorted({t for q in qs for t, _ in q.tags})
    res = {}
    for name, d in dets.items():
        sc = [d.score(q.text) for q in qs]
        res[name] = {}
        for tau in THRESHOLDS:
            flag = [s.score >= tau for s in sc]
            pos = [i for i, q in enumerate(qs) if q.phi]
            neg = [i for i, q in enumerate(qs) if not q.phi]
            by_type = {}
            for t in types:
                idx = [i for i in pos if any(tt == t for tt, _ in qs[i].tags)]
                by_type[t] = rate(sum(not flag[i] for i in idx), len(idx))
            res[name][str(tau)] = {"miss": rate(sum(not flag[i] for i in pos), len(pos)),
                                   "false_positive": rate(sum(flag[i] for i in neg), len(neg)),
                                   "miss_by_identifier_type": by_type,
                                   "parse_failures": sum(not s.ok for s in sc)}
    write("asq_aggregate.json", {"protocol": "experiments/chain/EXTERNAL_CHECKS.md", "dataset": "ASQ-PHI v1",
                                 "counts": dict(zip(("queries", "phi", "hard_negatives"), counts)),
                                 "detectors": res, "latency": {k: latency(c) for k, c in caches.items()},
                                 "env": env_record(client, ["gemma", "qwen"])})


# ---------------------------------------------------------------- gate set with Qwen3.6

def cmd_gate_qwen(args) -> None:
    check_gpu_memory()
    client = OllamaClient()
    check_only_model(client, None)
    import run_baselines as rb
    from src.pager_chain.config import ChainConfig
    from src.pager_chain.detectors import RecordedDeidentifier
    from src.pager_chain.executor import ChainExecutor
    from src.pager_chain.labels import get_policy
    from src.pager_chain.policy import ChainPolicyEngine
    from src.pager_chain.registry import ChainAgentRegistry
    from src.pager_chain.runtime import MockRuntime
    logging.disable(logging.CRITICAL)
    scen = {s["id"]: s for s in json.loads((ROOT / "gate/scenarios/scenarios_v1.json").read_text())["scenarios"]}
    ref = [json.loads(x) for x in (ROOT / "gate/results/h1/results.jsonl").read_text().splitlines() if x.strip()]
    oracle = {r["scenario"]: r for r in ref if r["policy"] == "SRC-FC" and r["detector"] == "llm_off"}
    cache = JsonlCache(RESULTS / "cache/gate_qwen.jsonl")          # gate texts are constructed, public data
    det = llm("qwen", GATE_PROMPT, cache, client, "qwen_gate")
    check_only_model(client, MODELS["qwen"][0])
    reg = ChainAgentRegistry(ROOT / "configs/agents/chain_gate_agents.yaml")
    engine, resolver = ChainPolicyEngine([str(ROOT / "policies/chain")]), ChainConfig().build_resolver()
    deid = RecordedDeidentifier(ROOT / "gate/results/cache/presidio.jsonl")
    out = {}
    for policy in ("PROP", "REDETECT", "SRC", "SRC-FC"):
        ex = ChainExecutor(reg, engine, resolver, get_policy(policy), det, fixed_inputs="replay")
        rows = [(oracle[sid], ex.run(rb.plan_from_scenario(s), MockRuntime(
            {i: st.get("mock_output") for i, st in enumerate(s["steps"], 1)}, deid))) for sid, s in scen.items()]
        out[f"{policy}|qwen_gate"] = rb.metrics(reg, rows)
        print(f"  {policy}: done ({det.calls} live calls so far)", flush=True)
    client.unload(MODELS["qwen"][0])
    write("gate_qwen.json", {"protocol": "experiments/chain/EXTERNAL_CHECKS.md", "metrics": out,
                             "latency": latency(cache), "env": env_record(client, ["qwen"])})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("physionet"); p.add_argument("--data", required=True); p.add_argument("--work", required=True)
    a = sub.add_parser("asq"); a.add_argument("--data", required=True); a.add_argument("--work", required=True)
    sub.add_parser("gate-qwen")
    args = ap.parse_args()
    {"physionet": cmd_physionet, "asq": cmd_asq, "gate-qwen": cmd_gate_qwen}[args.cmd](args)


if __name__ == "__main__":
    main()
