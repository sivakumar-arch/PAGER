# Paper 2 closest-work baselines (specification, fixed before any baseline run)

Written 24 Dec 2026, before `run_baselines.py` was run. Commit this file before running the script; the results commit follows.

## Question

How does a provenance-only information-flow gate, in the style of FIDES (labels from data sources, propagated by join, no content-checked declassification), compare with PAGER-Chain's SRC-FC on the frozen gate set?

## Baselines

Both run through the same `ChainExecutor`, Rego policy, registry and cost-aware resolver as PAGER-Chain, so the only difference is how labels are assigned.

| Id | Entry label (hop 1, no record access, no open session) | Record access, open session | Later hops | After a declassifier |
|---|---|---|---|---|
| **PROV-OPT** | NONPHI (no inference: the request is trusted as non-sensitive) | PHI (declared) | join | **stays PHI** (no verified declassification) |
| **PROV-CONS** | PHI (no inference: the request is treated as sensitive) | PHI (declared) | join | **stays PHI** |

Implementation: label policy SRC with a constant entry detector (score 0.0 for PROV-OPT, 1.0 for PROV-CONS) and a constant verifier (score 1.0, so the label after a declassifier is always PHI).

## Fidelity note

- Modelled: FIDES's confidentiality labels from data provenance, monotone propagation, and a policy check before each tool call (here: before each hop's agent selection).
- Not modelled: integrity labels; FIDES's quarantined LLM with constrained, typed outputs. That mechanism relaxes labels only for low-capacity outputs (booleans, enums); every capability in this workload returns free text, so it would not apply. FIDES does not choose among agents; agent selection here is the same cost-aware resolver for every system.
- The two entry variants bracket what a provenance-only gate can do with a user request that has no declared source: trust it or distrust it.

## Comparison

Against SRC-FC with the gate's best non-author detector (D* = `llm_off`, frozen results) and, for reference, SRC-FC with Presidio.

## Metrics

Same definitions and denominators as the frozen protocol (section 7): FA (full 50, standard 43), FD_neg (full 26, standard 16), FD_all, OR (completed feasible), with Wilson 95% intervals; plus stratum-D downstream counts and scenario lists. True labels, feasibility and oracle agents are read from the frozen gate results; nothing is re-annotated.

## Expected direction (stated before running)

- PROV-OPT: false allows wherever PHI enters only through the request text (strata C positives and similar), since nothing inspects it.
- PROV-CONS: no such false allows, but extra cost (over-restriction) or denials on non-PHI requests.
- Both: no translation of de-identified text is ever allowed (denials in stratum D), and de-identified summaries go to the costlier compliant summariser (over-restriction), because de-identification never lowers the label.
