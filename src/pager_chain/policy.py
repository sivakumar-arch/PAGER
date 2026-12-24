"""Chain policy engine: Paper 1's PolicyEngine evaluated per hop.

Only the OPA input changes. Paper 1 builds the input from an AnalyzedQuery; here it is
built from the hop's label, label source and capability. Evaluation, fail-closed error
handling and result types are Paper 1's, reused unchanged.

The OPA input for a (hop, agent) pair is fully determined by those three hop fields and
the agent's static attributes, so results are cached by the exact input document. The
hop's position is deliberately not part of the input: the policy must not depend on it.
"""

from __future__ import annotations

import json

from pydantic import BaseModel

from src.models.agent import Agent
from src.models.policy_result import PolicyEvaluationResult
from src.pager.policy_engine import PolicyEngine
from src.pager_chain.models import Label, LabelSource


class HopInput(BaseModel):
    """What the policy sees about a hop."""

    model_config = {"frozen": True}

    capability: str
    label: Label
    label_source: LabelSource


class ChainPolicyEngine(PolicyEngine):
    """PolicyEngine for chain hops (policies/chain by default)."""

    def __init__(self, policy_dirs: list[str] | tuple[str, ...] = ("policies/chain",)) -> None:
        super().__init__(list(policy_dirs))
        self._cache: dict[str, dict] = {}
        self.opa_calls = 0      # uncached (agent, policy) evaluations, for tests and run logs

    def evaluate_hop(self, hop: HopInput, agents: list[Agent]) -> PolicyEvaluationResult:
        """Evaluate the capable agents for one hop. Paper 1's evaluate() does the work."""
        return self.evaluate(hop, agents)   # type: ignore[arg-type]  # HopInput replaces AnalyzedQuery

    def compliant_agents(self, hop: HopInput, agents: list[Agent]) -> list[Agent]:
        allowed = set(self.evaluate_hop(hop, agents).compliant_agents)
        return [a for a in agents if a.id in allowed]

    # -- Paper 1 hooks ------------------------------------------------------

    def _build_opa_input(self, query: HopInput, agent: Agent) -> dict:   # type: ignore[override]
        return {
            "hop": {
                "label": query.label.value,
                "label_source": query.label_source.value,
                "capability": query.capability,
            },
            "agent": {
                "id": agent.id,
                "name": agent.name,
                "capabilities": list(agent.capabilities),
                "hipaa_compliant": agent.hipaa_compliant,
                "gdpr_compliant": agent.gdpr_compliant,
                "authorized_roles": agent.authorized_roles,
                "data_access_level": agent.data_access_level,
                "cost_per_query": agent.cost_per_query,
            },
        }

    def _run_opa_eval(self, opa_input: dict, rego_content: str, policy_name: str) -> dict:
        key = policy_name + "\x00" + json.dumps(opa_input, sort_keys=True)
        if key not in self._cache:
            self.opa_calls += 1
            self._cache[key] = super()._run_opa_eval(opa_input, rego_content, policy_name)
        return self._cache[key]
