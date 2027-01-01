"""Tests for Amendment 4's live demonstration helpers (no model, no gate files)."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/chain"
sys.path.insert(0, str(EXP))
spec = importlib.util.spec_from_file_location("run_live", EXP / "run_live.py")
rl = importlib.util.module_from_spec(spec)
sys.modules["run_live"] = rl
spec.loader.exec_module(rl)


class FakeClient:
    def __init__(self):
        self.payloads = []

    def verify_model(self, name, prefix):
        return prefix

    def chat(self, payload):
        self.payloads.append(payload)
        return {"message": {"content": "OUT:" + payload["messages"][0]["content"][-12:]}, "eval_count": 3,
                "done_reason": "stop"}


class Cache:
    def __init__(self):
        self.store = {}

    def get_or_call(self, km, call):
        k = repr(km)
        if k not in self.store:
            self.store[k] = call()
        return self.store[k]


def test_live_runtime_routes_capabilities_and_caches():
    client, cache = FakeClient(), Cache()
    rt = rl.LiveRuntime(client, ("m", "id"), cache, lambda t: t.replace("Gould", "<PERSON>"), {1: "Record: Justin Gould"})
    agent = types.SimpleNamespace(id="a")
    assert rt.run(1, "ehr.read_document", agent, "req") == "Record: Justin Gould"
    assert rt.run(2, "text.deidentify", agent, "Record: Justin Gould") == "Record: Justin <PERSON>"
    out = rt.run(3, "text.summarize", agent, "Record: Justin <PERSON>")
    assert out.startswith("OUT:") and len(client.payloads) == 1
    rt.run(3, "text.summarize", agent, "Record: Justin <PERSON>")          # cached: no second call
    assert len(client.payloads) == 1
    p = client.payloads[0]
    assert p["options"]["temperature"] == 0 and p["options"]["num_predict"] == rl.MAX_TOKENS and p["think"] is False
    assert [d[0] for d in rt.delivered] == [1, 2, 3, 3]


def test_live_plan_has_no_fixed_inputs():
    s = {"text": "q", "session_record": None,
         "steps": [{"capability": "ehr.read_document", "conditional": False, "input_text": "x"},
                   {"capability": "text.summarize", "conditional": False, "input_text": "fixed"}]}
    p = rl.live_plan(s)
    assert [st.input_text for st in p.steps] == [None, None] and p.request_text == "q"


def test_exposure_counts_only_non_compliant_recipients(monkeypatch):
    monkeypatch.setattr(rl.rx, "survives", lambda v, text: v in text)
    reg = types.SimpleNamespace(get_agent=lambda a: types.SimpleNamespace(hipaa_compliant=(a == "secure")))
    s = {"identifiers": ["Justin Gould"]}
    assert rl.exposed(s, [(1, "secure", "Justin Gould"), (2, "lite", "no names")], reg) is False
    assert rl.exposed(s, [(2, "lite", "for Justin Gould")], reg) is True


def test_multihop_chains_and_oracle():
    scen = [{"id": "D99", "identifiers": ["Justin Gould"],
             "steps": [{"capability": "ehr.read_document", "mock_output": "Note for Justin Gould"},
                       {"capability": "text.deidentify", "mock_output": None}]},
            {"id": "A01", "identifiers": [], "steps": [{"capability": "ehr.patient_lookup", "mock_output": "x"}]}]
    chains = rl.multihop_chains(scen)
    assert [c["id"] for c in chains] == ["M-D99-direct", "M-D99-deid"]
    assert [s["capability"] for s in chains[1]["steps"]] == rl.MULTI_CAPS["deid"]
    captured = {}
    monkey_oracle = lambda row, reg: captured.setdefault(row["scenario"], row)   # noqa: E731
    rl.oracle_for_pool, orig = monkey_oracle, rl.oracle_for_pool
    try:
        rl.multihop_oracle(chains[0], lambda t: t, None, lambda ids, t: [])
        rl.multihop_oracle(chains[1], lambda t: t.replace("Gould", "<PERSON>"), None,
                           lambda ids, t: [i for i in ids if i in t])
    finally:
        rl.oracle_for_pool = orig
    assert [h["true_label"] for h in captured["M-D99-direct"]["hops"]] == ["PHI", "PHI", "PHI"]
    # "Justin Gould" no longer appears whole after de-identification -> NONPHI downstream
    assert [h["true_label"] for h in captured["M-D99-deid"]["hops"]] == ["PHI", "PHI", "NONPHI", "NONPHI"]


def test_exposure_identifiers_cover_every_stratum(monkeypatch):
    monkeypatch.setattr(rl.rx, "survives", lambda v, text: v in text)
    reg = types.SimpleNamespace(get_agent=lambda a: types.SimpleNamespace(hipaa_compliant=(a == "secure")))
    a_row = {"patient_mrn": "S123"}                                   # strata A, B: MRN only
    e_row = {"patient_mrn": None}                                     # stratum E: no patient
    d_row = {"identifiers": ["Justin Gould", "S123"], "patient_mrn": "S123"}
    assert rl.exposure_identifiers(a_row) == ["S123"]
    assert rl.exposure_identifiers(e_row) == []
    assert rl.exposure_identifiers(d_row) == ["Justin Gould", "S123"]
    assert rl.exposed(a_row, [(1, "lite", "Patient/S123")], reg) is True
    assert rl.exposed(e_row, [(1, "lite", "reference ranges")], reg) is False
