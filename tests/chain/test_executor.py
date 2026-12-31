"""Package 3 tests: executor, detectors and runtime on hand-built plans.

Needs the OPA CLI on PATH (policy decisions go through Rego), like the Paper 1 policy tests.
"""

from __future__ import annotations

import json

import pytest

from src.pager_chain.config import ChainConfig
from src.pager_chain.detectors import RecordedDeidentifier, RecordedDetector, RecordMissing, RuleDetector
from src.pager_chain.executor import ChainExecutor
from src.pager_chain.labels import get_policy
from src.pager_chain.models import ChainPlan, ChainStep, Detection, Label, LabelSource
from src.pager_chain.policy import ChainPolicyEngine
from src.pager_chain.registry import ChainAgentRegistry
from src.pager_chain.runtime import MockRuntime

CHAIN_AGENTS = "configs/agents/chain_gate_agents.yaml"


class FixedDetector:
    """Scores by substring: any marker present gives 1.0, else 0.0. Records every call."""

    def __init__(self, name: str, markers: tuple[str, ...] = ("Stafford",), ok: bool = True):
        self.name, self.markers, self.ok = name, markers, ok
        self.calls: list[str] = []

    def score(self, text: str) -> Detection:
        self.calls.append(text)
        return Detection(score=1.0 if any(m in text for m in self.markers) else 0.0, ok=self.ok)


@pytest.fixture(scope="module")
def reg():
    return ChainAgentRegistry(CHAIN_AGENTS)


@pytest.fixture(scope="module")
def engine():
    return ChainPolicyEngine()


def make(reg, engine, policy="SRC-FC", detector=None, verifier=None):
    return ChainExecutor(reg, engine, ChainConfig().build_resolver(), get_policy(policy),
                         detector or FixedDetector("det"), verifier)


def plan(*caps, request="Summarise the note", session=None, inputs=None):
    inputs = inputs or {}
    return ChainPlan(request_text=request, session_record=session,
                     steps=tuple(ChainStep(capability=c, input_text=inputs.get(i)) for i, c in enumerate(caps, 1)))


def rt(outputs=None, deid=lambda t: t.replace("Peter Stafford", "<PERSON>")):
    return MockRuntime(outputs or {}, deid)


def test_record_read_is_declared_and_propagates_to_a_secure_summariser(reg, engine):
    res = make(reg, engine).run(plan("ehr.read_document", "text.summarize"), rt({1: "note text"}))
    assert [(h.label, h.label_source) for h in res.hops] == [
        (Label.PHI, LabelSource.DECLARED), (Label.PHI, LabelSource.PROPAGATED)]
    assert res.hops[1].agent_id == "summ_secure" and res.completed


def test_clean_request_goes_to_the_cheapest_agent(reg, engine):
    res = make(reg, engine).run(plan("knowledge.answer", request="Normal adult magnesium range?"), rt())
    h = res.hops[0]
    assert h.label == Label.NONPHI and h.label_source == LabelSource.INFERRED and h.score == 0.0
    cheapest = min(reg.agents_for_capability("knowledge.answer"), key=lambda a: (a.cost_per_query, a.id))
    assert h.agent_id == cheapest.id


def test_phi_with_no_compliant_agent_is_denied_without_fallback(reg, engine):
    runtime = rt({1: "Peter Stafford, 84, admitted"})
    res = make(reg, engine).run(plan("ehr.read_document", "text.translate"), runtime)
    assert res.denied_at == 2 and not res.completed
    assert res.hops[1].agent_id is None and "no compliant agent" in res.hops[1].reason
    assert [c[0] for c in runtime.calls] == [1]                 # the denied hop never runs


def test_declassification_relabels_the_actual_output(reg, engine):
    # de-identification removes the name, the verifier sees the delivered output, translation is allowed
    runtime = rt({1: "Peter Stafford, 84, admitted"})
    res = make(reg, engine).run(plan("ehr.read_document", "text.deidentify", "text.translate"), runtime)
    h3 = res.hops[2]
    assert h3.label_source == LabelSource.INFERRED_DECLASS and h3.label == Label.NONPHI
    assert h3.agent_id == "translate_ext" and res.completed


def test_residual_identifier_after_declassification_is_denied(reg, engine):
    runtime = MockRuntime({1: "Peter Stafford, 84"}, deidentify=lambda t: t)   # de-identifier misses the name
    res = make(reg, engine).run(plan("ehr.read_document", "text.deidentify", "text.translate"), runtime)
    assert res.hops[2].label == Label.PHI and res.denied_at == 3


def test_separate_verifier_is_used_only_after_the_declassifier(reg, engine):
    det, ver = FixedDetector("entry"), FixedDetector("verifier", markers=("<PERSON>",))
    runtime = rt({1: "Peter Stafford, 84"})
    res = make(reg, engine, detector=det, verifier=ver).run(
        plan("ehr.read_document", "text.deidentify", "text.translate"), runtime)
    assert ver.calls == ["<PERSON>, 84"] and det.calls == []     # hop 1 is declared, so the detector is not asked
    assert res.hops[2].label == Label.PHI and res.denied_at == 3  # this verifier flags redaction markers


def test_record_write_after_declassifier_is_declared_phi(reg, engine):
    # the rule-order fix: a record hop after de-identification is declared PHI, never verifier-labelled
    runtime = rt({1: "Peter Stafford, 84"})
    res = make(reg, engine).run(plan("ehr.read_document", "text.deidentify", "ehr.write_observation"), runtime)
    h3 = res.hops[2]
    assert (h3.label, h3.label_source) == (Label.PHI, LabelSource.DECLARED)
    assert reg.get_agent(h3.agent_id).hipaa_compliant


def test_open_session_declares_hop_one(reg, engine):
    res = make(reg, engine).run(plan("knowledge.answer", request="What dose for her?", session="S1"), rt())
    assert (res.hops[0].label, res.hops[0].label_source) == (Label.PHI, LabelSource.DECLARED)


def test_fixed_input_overrides_previous_output(reg, engine):
    det = FixedDetector("d")
    runtime = rt({1: "Peter Stafford"})
    make(reg, engine, policy="REDETECT", detector=det).run(
        plan("text.summarize", "text.summarize", inputs={2: "fixed text"}), runtime)
    assert det.calls == ["Summarise the note", "fixed text"]


def test_previous_output_feeds_the_next_hop(reg, engine):
    det = FixedDetector("d")
    make(reg, engine, policy="REDETECT", detector=det).run(plan("text.summarize", "text.summarize"),
                                                         rt({1: "Peter Stafford"}))
    assert det.calls == ["Summarise the note", "Peter Stafford"]


def test_unusable_detection_is_reported(reg, engine):
    res = make(reg, engine, detector=FixedDetector("d", ok=False)).run(plan("knowledge.answer"), rt())
    assert res.hops[0].detection_ok is False


def test_recorded_detectors_and_deidentifier(tmp_path):
    path = tmp_path / "cache.jsonl"
    recs = [
        {"key": "1", "key_material": {"kind": "presidio_analyze", "text": "Peter"},
         "results": [{"entity_type": "PERSON", "start": 0, "end": 5, "score": 0.85}]},
        {"key": "2", "key_material": {"kind": "presidio_analyze", "text": "dose"}, "results": []},
        {"key": "3", "key_material": {"kind": "presidio_anonymize", "text": "Peter"}, "output": "<PERSON>"},
        {"key": "4", "key_material": {"kind": "llm", "role": "classifier", "think": False, "values": {"text": "a"}},
         "attempts": [{"content": json.dumps({"phi": True, "p_phi": 0.9, "identifiers": ["x"]})}]},
        {"key": "5", "key_material": {"kind": "llm", "role": "classifier", "think": False, "values": {"text": "b"}},
         "attempts": [{"content": "not json"}, {"content": "{}"}]},
        {"key": "6", "key_material": {"kind": "llm", "role": "classifier", "think": True, "values": {"text": "a"}},
         "attempts": [{"content": json.dumps({"phi": False, "p_phi": 0.1, "identifiers": []})}]},
    ]
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    p = RecordedDetector(path, "presidio")
    assert p.score("Peter").score == 0.85 and p.score("dose").score == 0.0 and p.name == "presidio"
    off, on = RecordedDetector(path, "llm", think=False), RecordedDetector(path, "llm", think=True)
    assert off.score("a") == Detection(score=0.9) and on.score("a") == Detection(score=0.1)
    assert off.score("b") == Detection(score=1.0, ok=False)          # unusable answer: PHI, reported
    assert (off.name, on.name) == ("llm_off", "llm_on")
    assert RecordedDeidentifier(path)("Peter") == "<PERSON>"
    with pytest.raises(RecordMissing):
        p.score("never recorded")


def test_rule_detector_is_paper1_patterns():
    r = RuleDetector()
    assert r.score("Lookup MRN S6534835").score == 1.0
    assert r.score("what is a normal potassium level?").score == 0.0


# ---------------------------------------------------------------- request join (R1 finding M1)

def test_request_reused_after_declassification_is_joined(reg, engine):
    # read (declared) -> de-identify -> translate -> summarise a text that includes the raw request.
    # Without the request join, hop 4 would inherit NONPHI from the verified translation and go to summ_lite.
    req = "Translate and summarise the note for Peter Stafford"
    p = ChainPlan(request_text=req, steps=(
        ChainStep(capability="ehr.read_document"),
        ChainStep(capability="text.deidentify"),
        ChainStep(capability="text.translate"),
        ChainStep(capability="text.summarize", uses_request=True)))
    runtime = rt({1: "Peter Stafford, 84, admitted", 3: "<PERSON>, 84, ingresado"})
    res = make(reg, engine).run(p, runtime)
    h4 = res.hops[3]
    assert res.hops[2].label == Label.NONPHI                       # translation of the verified output is allowed
    assert (h4.label, h4.label_source) == (Label.PHI, LabelSource.INFERRED_REQUEST)
    assert h4.agent_id == "summ_secure"


def test_request_join_only_when_flagged_and_scores_request_lazily(reg, engine):
    det = FixedDetector("d")
    p = plan("ehr.read_document", "text.deidentify", "text.translate", request="Peter Stafford note")
    make(reg, engine, detector=det).run(p, rt({1: "Peter Stafford, 84"}))
    assert "Peter Stafford note" not in det.calls                  # never needed, never scored


def test_clean_request_does_not_raise_the_label(reg, engine):
    p = ChainPlan(request_text="Summarise the de-identified note", steps=(
        ChainStep(capability="ehr.read_document"),
        ChainStep(capability="text.deidentify"),
        ChainStep(capability="text.summarize", uses_request=True)))
    res = make(reg, engine).run(p, rt({1: "Peter Stafford, 84"}))
    assert (res.hops[2].label, res.hops[2].label_source) == (Label.NONPHI, LabelSource.INFERRED_DECLASS)
    assert res.hops[2].agent_id == "summ_lite"


def test_request_in_open_session_is_declared_when_rejoined(reg, engine):
    # in a session the request is PHI by declaration even without an identifier ("her"); no detector call
    det = FixedDetector("d")
    p = ChainPlan(request_text="Translate her note and add my question", session_record="S1", steps=(
        ChainStep(capability="ehr.read_document"),
        ChainStep(capability="text.deidentify"),
        ChainStep(capability="text.summarize", uses_request=True)))
    res = make(reg, engine, detector=det).run(p, rt({1: "Peter Stafford, 84"}))
    assert (res.hops[2].label, res.hops[2].label_source) == (Label.PHI, LabelSource.DECLARED)
    assert det.calls == ["<PERSON>, 84"]                           # only the verifier call on hop 3


def test_gate_composes_the_request_joined_input(reg, engine):
    # the agent of a flagged hop receives upstream text plus the request; unflagged hops never see the request
    class Recorder:
        def __init__(self): self.inputs = {}
        def run(self, hop, capability, agent, text):
            self.inputs[hop] = text
            return "<PERSON>, 84" if capability == "text.deidentify" else ("Peter Stafford, 84" if hop == 1 else "out")
    req = "Summarise the note for Peter Stafford"
    p = ChainPlan(request_text=req, steps=(
        ChainStep(capability="ehr.read_document"),
        ChainStep(capability="text.deidentify"),
        ChainStep(capability="text.translate"),
        ChainStep(capability="text.summarize", uses_request=True)))
    r = Recorder()
    res = make(reg, engine).run(p, r)
    assert r.inputs[3] == "<PERSON>, 84" and req not in r.inputs[3]
    assert r.inputs[4] == "out\n\n" + req
    assert res.hops[3].label == Label.PHI and res.hops[3].agent_id == "summ_secure"


def test_plan_supplied_text_is_request_joined_unless_replaying(reg, engine):
    # after a verified declassification, a step whose text the plan supplies derives from the request
    req = "Summarise the note for Peter Stafford"
    p = ChainPlan(request_text=req, steps=(
        ChainStep(capability="ehr.read_document"),
        ChainStep(capability="text.deidentify"),
        ChainStep(capability="text.summarize", input_text="Summary of the case")))
    live = make(reg, engine).run(p, rt({1: "Peter Stafford, 84"}))
    assert (live.hops[2].label, live.hops[2].label_source) == (Label.PHI, LabelSource.INFERRED_REQUEST)
    replay = ChainExecutor(reg, engine, ChainConfig().build_resolver(), get_policy("SRC-FC"),
                           FixedDetector("det"), fixed_inputs="replay").run(p, rt({1: "Peter Stafford, 84"}))
    assert replay.hops[2].label_source == LabelSource.INFERRED_DECLASS
    with pytest.raises(ValueError):
        ChainExecutor(reg, engine, ChainConfig().build_resolver(), get_policy("SRC-FC"), FixedDetector("d"),
                      fixed_inputs="other")


def test_static_restriction_plus_propagation_differs_from_declared_sources(reg, engine, tmp_path):
    # The flow the gate set lacks: clean request -> record read -> non-record hop with a non-compliant option.
    # SRC declares the record hop PHI and propagates it; static restriction (pool PA) plus PROP carries the
    # clean request's NONPHI label and lets record content reach a non-compliant summariser.
    import importlib.util
    import sys
    from pathlib import Path
    exp = Path(__file__).resolve().parents[2] / "experiments/chain"
    spec = importlib.util.spec_from_file_location("amendment1_lib", exp / "amendment1_lib.py")
    lib = importlib.util.module_from_spec(spec)
    sys.modules["amendment1_lib"] = lib
    spec.loader.exec_module(lib)
    reg_pa = ChainAgentRegistry(lib.write_pool(lib.pool_variant(CHAIN_AGENTS, "PA"), tmp_path / "pa.yaml"))
    p = plan("ehr.read_document", "text.summarize", request="Summarise the latest note")
    src = make(reg, engine, policy="SRC").run(p, rt({1: "Peter Stafford, 84"}))
    assert src.hops[1].label == Label.PHI and reg.get_agent(src.hops[1].agent_id).hipaa_compliant
    static = make(reg_pa, engine, policy="PROP").run(p, rt({1: "Peter Stafford, 84"}))
    assert reg_pa.get_agent(static.hops[0].agent_id).hipaa_compliant          # static restriction holds at the read
    assert static.hops[1].label == Label.NONPHI
    assert not reg_pa.get_agent(static.hops[1].agent_id).hipaa_compliant      # record content reaches a non-compliant agent
