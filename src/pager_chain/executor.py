"""Chain executor: label, filter, resolve and dispatch each hop of a plan.

Per hop:
  1. label the hop with the configured label policy (declared, inferred or propagated);
     after a declassifier the verifier labels the declassifier's actual output
     (verify-before-declassify);
  2. ask the capability registry for capable agents;
  3. keep those the Rego policy allows (ChainPolicyEngine, through OPA);
  4. if none remain, deny the chain at this hop (no fallback to the full pool);
  5. otherwise pick one with Paper 1's ConflictResolver and run it.

The executor never chooses an agent outside the policy-compliant set, and it stops at the
first denied hop.
"""

from __future__ import annotations

from src.models.policy_result import PolicyEvaluationResult
from src.pager.conflict_resolver import ConflictResolver
from src.pager_chain.detectors import Detector
from src.pager_chain.labels import HopContext, LabelPolicy, decide_label
from src.pager_chain.models import ChainPlan, ChainResult, Detection, HopDecision, Label
from src.pager_chain.policy import ChainPolicyEngine, HopInput
from src.pager_chain.registry import ChainAgentRegistry
from src.pager_chain.runtime import AgentRuntime


class ChainExecutor:
    def __init__(self, registry: ChainAgentRegistry, policy_engine: ChainPolicyEngine,
                 resolver: ConflictResolver, label_policy: LabelPolicy, detector: Detector,
                 verifier: Detector | None = None, fixed_inputs: str = "join_request") -> None:
        """fixed_inputs: how a step's plan-supplied `input_text` is labelled after hop 1.
        "join_request" (default): the planner sees only the request, so its text derives from the request;
        the step is treated as request-joined (rule 5). "replay": `input_text` stands for a recorded mock
        output; used only to replay the frozen gate scenarios."""
        if fixed_inputs not in ("join_request", "replay"):
            raise ValueError(f"unknown fixed_inputs mode {fixed_inputs!r}")
        self.fixed_inputs = fixed_inputs
        self.registry, self.policy_engine, self.resolver = registry, policy_engine, resolver
        self.label_policy, self.detector = label_policy, detector
        self.verifier = verifier or detector
        self._memo: dict[tuple[str, str], Detection] = {}

    def _scorer(self, det: Detector):
        def score(text: str) -> Detection:
            key = (det.name, text)
            if key not in self._memo:
                self._memo[key] = det.score(text)
            return self._memo[key]
        return score

    def run(self, plan: ChainPlan, runtime: AgentRuntime) -> ChainResult:
        detect, verify = self._scorer(self.detector), self._scorer(self.verifier)
        hops: list[HopDecision] = []
        upstream: Label | None = None
        prev_output: str | None = None
        prev_declassifier = False

        for k, step in enumerate(plan.steps, 1):
            spec = self.registry.capability(step.capability)
            text = step.input_text if step.input_text is not None else (
                plan.request_text if k == 1 else (prev_output or ""))
            # The gate, not the plan, composes a request-joined input: the request is sent iff the hop is
            # flagged, and the same flag drives the request join in the label rule (rule 5). `text` is the
            # upstream part that the verifier scores; `sent` is what the agent receives.
            sent = f"{text}\n\n{plan.request_text}" if (k > 1 and step.uses_request) else text
            ctx = HopContext(hop=k, request_text=plan.request_text, hop_input=text,
                             record_access=spec.touches_record, session_open=plan.session_record is not None,
                             after_declassifier=prev_declassifier, upstream=upstream,
                             uses_request=step.uses_request or (
                                 k > 1 and step.input_text is not None and self.fixed_inputs == "join_request"))
            label, source, det = decide_label(self.label_policy, ctx, detect, verify)

            capable = self.registry.agents_for_capability(step.capability)
            result: PolicyEvaluationResult = self.policy_engine.evaluate_hop(
                HopInput(capability=step.capability, label=label, label_source=source), capable)
            common = dict(hop=k, capability=step.capability, label=label, label_source=source,
                          score=det.score if det else None, detection_ok=det.ok if det else True)

            if not result.compliant_agents:
                hops.append(HopDecision(**common, agent_id=None,
                                        reason=f"no compliant agent for {step.capability} at label {label.value}"))
                break

            chosen = self.resolver.resolve(capable, result)
            agent = self.registry.get_agent(chosen.selected_agent_id)
            hops.append(HopDecision(**common, agent_id=agent.id, reason=chosen.selection_reason))
            prev_output = runtime.run(k, step.capability, agent, sent)
            upstream = label
            prev_declassifier = spec.declassifier

        return ChainResult(plan=plan, hops=hops, label_policy=self.label_policy.name,
                           resolver_strategy=self.resolver.default_strategy)
