"""Print the committed aggregates and settings needed for the round 3 revision of Paper 2. Read-only.

Reads only committed result aggregates (counts and rates), the gate prompt file and the gate code. It prints
no PhysioNet or ASQ-PHI text and calls no model.

    .venv/bin/python3.15 experiments/chain/print_round3.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments/chain/results"


def load(name: str) -> dict:
    return json.loads((RES / name).read_text())


def kn(o) -> str:
    return f"{o['k']}/{o['n']}" if isinstance(o, dict) and "k" in o and "n" in o else str(o)


def walk(o, path, keep):
    """Yield (path, k/n) for every rate dict whose path passes KEEP."""
    if isinstance(o, dict):
        if "k" in o and "n" in o:
            p = "/".join(path)
            if keep(p):
                yield p, kn(o)
            return
        for k, v in o.items():
            yield from walk(v, path + [str(k)], keep)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from walk(v, path + [str(i)], keep)


def section(title: str) -> None:
    print(f"\n==== {title}")


def main() -> None:
    section("1. Gate prompt (gate/prompts/phi_classifier.txt)")
    print((ROOT / "gate/prompts/phi_classifier.txt").read_text())

    section("2. PhysioNet matrix, value rule, tau 0.2: leak_blocked, redacted_released, no_phi_released")
    m = load("physionet_matrix_aggregate.json")["metrics"]
    for dd in ("presidio_deid", "philter_deid"):
        for an in ("primary", "secondary"):
            for v, r in m[dd][an]["verifiers"].items():
                x = r["0.2"]
                print(dd, an, v, kn(x.get("leak_blocked")), kn(x.get("redacted_released")),
                      kn(x.get("no_phi_released")))

    section("3. Breakdown by kind (e1_kinds_aggregate.json), every rate")
    for p, v in walk(load("e1_kinds_aggregate.json"), [], lambda p: True):
        print(p, v)

    section("4. Chains, gate pools (posthoc_chains.json): FA, record reads, identifiers, detector decisions")
    ph = load("posthoc_chains.json")["gate_pools_mocked"]
    for pool, systems in ph.items():
        for name, e in systems.items():
            if "accounting" not in e:
                print(pool, name, "not computed")
                continue
            a = e["accounting"]
            print(pool, name, "FA", e["metrics"]["FA"]["full"]["k"],
                  "| record reads", a["record_access_by_noncompliant_agent"]["chains"],
                  "| identifier delivered", a["identifier_delivered_to_noncompliant"]["chains"],
                  "| detector decisions", a["hops_labelled_by_detector"],
                  "| depending", a["hops_label_depends_on_detector"], "| hops", a["hops_decided"])

    section("5. E8 post hoc, control-clean and name rates (posthoc_e8.json, posthoc_e8_split.json)")
    for f in ("posthoc_e8.json", "posthoc_e8_split.json"):
        for p, v in walk(load(f), [], lambda p: "control_clean" in p or "name" in p.lower()):
            print(f, p, v)

    section("6. Environment records")
    for f in ("asq_single_aggregate.json", "physionet_matrix_aggregate.json", "live_demo.json"):
        print(f, json.dumps(load(f).get("env"), sort_keys=True))

    section("7. Thinking settings in the gate code (lines mentioning think)")
    for py in sorted((ROOT / "gate").rglob("*.py")):
        for i, line in enumerate(py.read_text().splitlines(), 1):
            if "think" in line:
                print(f"{py.relative_to(ROOT)}:{i}: {line.strip()}")


if __name__ == "__main__":
    main()
