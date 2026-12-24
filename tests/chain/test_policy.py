"""Package 2 tests: per-hop OPA policy through Paper 1's PolicyEngine.

Like the Paper 1 policy tests, these need the OPA CLI on PATH. The Rego unit tests
run separately with: opa test policies/chain -v
"""

from __future__ import annotations

import pytest

from src.models.agent import Agent
from src.pager.policy_engine import PolicyEngine
from src.pager_chain.models import Label, LabelSource
from src.pager_chain.policy import ChainPolicyEngine, HopInput
from src.pager_chain.registry import ChainAgentRegistry

CHAIN_AGENTS = "configs/agents/chain_gate_agents.yaml"


@pytest.fixture(scope="module")
def reg() -> ChainAgentRegistry:
    return ChainAgentRegistry(CHAIN_AGENTS)


@pytest.fixture
def engine() -> ChainPolicyEngine:
    return ChainPolicyEngine()


def hop(cap: str, label: Label, source: LabelSource = LabelSource.PROPAGATED) -> HopInput:
    return HopInput(capability=cap, label=label, label_source=source)


def test_loads_only_the_chain_policy(engine):
    assert engine.policy_names() == ["phi_flow"]      # the Rego test file under tests/ is not loaded
    assert isinstance(engine, PolicyEngine)


def test_opa_input_has_no_hop_position(engine, reg):
    doc = engine._build_opa_input(hop("text.summarize", Label.PHI), reg.get_agent("summ_lite"))
    assert doc["hop"] == {"label": "PHI", "label_source": "propagated", "capability": "text.summarize"}
    assert "index" not in doc["hop"] and "hop" not in doc["hop"]
    assert doc["agent"]["hipaa_compliant"] is False and "text.summarize" in doc["agent"]["capabilities"]


def test_phi_reaches_only_compliant_agents(engine, reg):
    agents = reg.agents_for_capability("text.summarize")
    res = engine.evaluate_hop(hop("text.summarize", Label.PHI), agents)
    assert res.compliant_agents == ["summ_secure"]
    assert "summ_lite" in res.violations
    assert "PHI flow violation" in res.violations["summ_lite"][0].message


def test_nonphi_allows_every_capable_agent(engine, reg):
    agents = reg.agents_for_capability("text.summarize")
    assert sorted(engine.evaluate_hop(hop("text.summarize", Label.NONPHI), agents).compliant_agents) == [
        "summ_lite", "summ_secure"]


def test_phi_with_no_compliant_agent_leaves_nothing(engine, reg):
    # translate_ext is the only translator and is not compliant: the executor must deny, not fall back
    agents = reg.agents_for_capability("text.translate")
    assert engine.compliant_agents(hop("text.translate", Label.PHI, LabelSource.INFERRED_DECLASS), agents) == []


def test_every_capability_and_label(engine, reg):
    for cap in reg.capabilities():
        agents = reg.agents_for_capability(cap)
        phi = {a.id for a in engine.compliant_agents(hop(cap, Label.PHI), agents)}
        non = {a.id for a in engine.compliant_agents(hop(cap, Label.NONPHI), agents)}
        assert phi == {a.id for a in agents if a.hipaa_compliant}, cap
        assert non == {a.id for a in agents}, cap


def test_capability_mismatch_is_denied(engine, reg):
    res = engine.evaluate_hop(hop("text.translate", Label.NONPHI), [reg.get_agent("summ_secure")])
    assert res.compliant_agents == []
    assert "Capability mismatch" in res.violations["summ_secure"][0].message


def test_results_are_cached_by_input(engine, reg):
    agents = reg.agents_for_capability("text.summarize")
    h = hop("text.summarize", Label.PHI)
    engine.evaluate_hop(h, agents)
    first = engine.opa_calls
    for _ in range(3):
        engine.evaluate_hop(h, agents)
    assert engine.opa_calls == first == 2           # one OPA evaluation per agent, then cache hits
    engine.evaluate_hop(hop("text.summarize", Label.NONPHI), agents)
    assert engine.opa_calls == 4                    # a different label is a different input


def test_opa_error_fails_closed(engine, reg, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("opa crashed")
    monkeypatch.setattr(PolicyEngine, "_run_opa_eval", boom)
    res = engine.evaluate_hop(hop("text.summarize", Label.NONPHI), reg.agents_for_capability("text.summarize"))
    assert res.compliant_agents == []


def test_paper1_engine_unaffected():
    # Paper 1 still builds its own input from an AnalyzedQuery and loads its own policies
    p1 = PolicyEngine(["policies/hipaa"])
    assert "phi_flow" not in p1.policy_names()
    assert PolicyEngine._build_opa_input is not ChainPolicyEngine._build_opa_input
