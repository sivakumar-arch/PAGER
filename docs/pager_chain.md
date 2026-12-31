# PAGER-Chain (`src/pager_chain/`)

Policy-gated execution of multi-agent plans (Paper 2). It extends Paper 1 by subclassing; nothing under `src/pager/` or `policies/hipaa/` changes, and a one-step plan is Paper 1's single-agent dispatch.

## Per hop

1. **Label** the hop with the configured label policy (`labels.py`):
   - **Declared** PHI if the capability reads or writes a patient record, or at hop 1 if a record is open in the session (SRC, SRC-FC).
   - **Inferred after a declassifier:** the verifier scores the declassifier's actual output (verify-before-declassify). The verifier defaults to the entry detector.
   - **Inferred at hop 1** from the request text, otherwise **propagated** from the previous hop.
   - **Request join** (SRC, SRC-FC): a later hop whose input includes the original request (`ChainStep.uses_request`) takes the join of its label and the request's label. The request is scored at most once, only when needed. Without this, a request that was never scored (hop 1 declared) could reach a non-compliant agent after a declassifier (review R1, finding M1).
2. **Filter** the capable agents (`registry.py`) through the Rego v1 policy `policies/chain/phi_flow.rego` (`policy.py`, Paper 1's `PolicyEngine` with a per-hop OPA input). PHI goes only to HIPAA-compliant agents; unknown labels and capability mismatches are denied.
3. **Deny** the chain at this hop if no agent remains. There is no fallback to the full pool.
4. **Resolve** among the allowed agents with Paper 1's `ConflictResolver` (cost-aware by default, `configs/chain/pager_chain.yaml`) and **run** the agent (`runtime.py`). Its output feeds the next hop unless the plan fixes that hop's input.

Label policies (gate protocol section 6): PROP, REDETECT, SRC, SRC-FC (SRC with the fail-closed threshold 0.2 for inferred labels).

## Deviation from the frozen gate harness

Under SRC and SRC-FC, a record-access hop is declared PHI even when it directly follows a declassifier. The harness (`gate/harness/engine.py`) checks the after-declassifier rule first, so a record write after de-identification would be labelled by the verifier and could reach a non-compliant record agent, although protocol rule 3.2 makes it PHI. This was found while writing the guarantee (threat model, 28 Nov 2026). No frozen scenario and no H2 plan has a record hop directly after a declassifier, so all gate results are unchanged; `tests/chain/test_gate_equivalence.py` confirms this hop by hop. The gate files are not modified.

## Hop input

The gate composes every hop's input. The upstream part is the request text at hop 1 and the previous hop's output after that. If a step sets `uses_request`, the gate itself appends the request text to what it sends, and the same flag triggers the request join in the label rule; a plan can request the flag but cannot make the sent text and the label disagree. The verifier after a declassifier scores the upstream part; the request part is covered by the join. Agents are assumed stateless across hops (or isolated per chain): an agent's output depends only on its input for that hop.

Plan-supplied text (`ChainStep.input_text`) after hop 1 is treated as request-joined: the planner sees only the request, so any text it supplies derives from the request, and the step takes the join of its label and the request's label (`ChainExecutor(..., fixed_inputs="join_request")`, the default). The frozen gate scenarios use `input_text` to feed recorded mock outputs (each stands for the previous agent's output), so every replay of them runs with `fixed_inputs="replay"`, which keeps their results unchanged.

## Detectors

- `RuleDetector`: Paper 1's PII patterns.
- `RecordedDetector`, `RecordedDeidentifier`: replay recorded Presidio and LLM responses in the gate cache format. A missing record raises `RecordMissing`; replay never invents a response.
- Live Presidio and LLM adapters are added when a run needs new calls; they must write records in the same format.

## Reproducing the gate (checkpoint item M2)

```
opa test policies/chain -v
python -m pytest tests/chain -q
```

`test_gate_equivalence.py` runs all 4 policies x 4 detectors x 76 frozen scenarios (1,216 runs) from the committed gate cache and checks, at every hop, the same label, label source, agent and denial hop as `gate/results/h1/results.jsonl`, then recomputes FA, FD_neg, FD_all and OR (full and standard sets) from pager_chain's own decisions and compares them with `decision.json`. Needs the OPA CLI on PATH; no Presidio or Ollama.
