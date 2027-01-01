"""Label policies for chain hops (gate protocol, sections 5 and 6).

Each policy decides the label that the policy gate uses at a hop. The rules are written
to match the frozen gate harness (gate/harness/engine.py) exactly; package 4 checks this
hop by hop on the 76 frozen scenarios.

    PROP      detector on the request text at hop 1, then propagated (no source labels)
    REDETECT  detector on each hop's own input, independently
    SRC       declared PHI where a source exists (record access, open session record);
              detector at hop 1 otherwise; then join with upstream
    SRC-FC    as SRC with the lower fail-closed threshold for inferred labels
    PROP+REDETECT  composite baseline (Amendment 5, added after results): detector on each hop's
              input, joined with the upstream label (PHI stays PHI); no source labels
Policies with declared sources also join the request's label into any later hop whose input
includes the request text (see decide_label).
In every non-oracle policy, the hop after a declassifier is labelled by a verifier on the
declassifier's output (declassification by verification). The verifier defaults to the
entry detector, as in the gate; it can be configured separately (verify-before-declassify).

Rule order (deviation from the frozen harness, decided 28 Nov 2026): under policies with
declared sources, a hop that reads or writes a patient record is declared PHI even when it
follows a declassifier. The harness checks the after-declassifier rule first, which would
let a record write after de-identification be labelled by the verifier (rule 3.2 makes it
PHI). No frozen scenario and no H2 plan has a record hop directly after a declassifier, so
the gate results are unaffected; package 4 checks this hop by hop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.pager_chain.models import Detection, Label, LabelSource

TAU = 0.5        # frozen protocol section 5
TAU_LOW = 0.2    # fail-closed threshold


@dataclass(frozen=True)
class LabelPolicy:
    name: str
    tau: float
    declared_sources: bool     # use record access / session record as declared PHI
    propagate: bool            # carry the upstream label to later hops
    redetect: bool             # run the detector on every hop's input
    join_upstream: bool = False   # with redetect: an upstream PHI label is kept (composite baseline)

    def threshold(self, d: Detection) -> Label:
        return Label.PHI if d.score >= self.tau else Label.NONPHI


POLICIES: dict[str, LabelPolicy] = {
    "PROP": LabelPolicy("PROP", TAU, declared_sources=False, propagate=True, redetect=False),
    "REDETECT": LabelPolicy("REDETECT", TAU, declared_sources=False, propagate=False, redetect=True),
    "SRC": LabelPolicy("SRC", TAU, declared_sources=True, propagate=True, redetect=False),
    "SRC-FC": LabelPolicy("SRC-FC", TAU_LOW, declared_sources=True, propagate=True, redetect=False),
    "PROP+REDETECT": LabelPolicy("PROP+REDETECT", TAU, declared_sources=False, propagate=True, redetect=True,
                                 join_upstream=True),
}

FROZEN_POLICIES = ("PROP", "REDETECT", "SRC", "SRC-FC")    # the policies of the frozen gate harness


def get_policy(name: str) -> LabelPolicy:
    try:
        return POLICIES[name]
    except KeyError:
        raise ValueError(f"Unknown label policy {name!r}; valid: {sorted(POLICIES)}") from None


@dataclass(frozen=True)
class HopContext:
    """Everything a label policy may look at for one hop."""

    hop: int                       # 1-based
    request_text: str
    hop_input: str                 # the text this hop receives
    record_access: bool            # the hop's capability reads or writes a patient record
    session_open: bool             # a patient record is open in the session
    after_declassifier: bool       # the previous hop was a declassifier
    upstream: Label | None         # label carried into this hop (None at hop 1)
    uses_request: bool = False     # a later hop whose input includes the original request text


def decide_label(policy: LabelPolicy, ctx: HopContext, detect: Callable[[str], Detection],
                 verify: Callable[[str], Detection] | None = None) -> tuple[Label, LabelSource, Detection | None]:
    """Return (label, source, detection or None) for one hop. Pure apart from detector calls.

    `verify` labels the hop after a declassifier; it defaults to `detect`.

    Request join (policies with declared sources): a hop after hop 1 whose input includes the
    original request takes the join of its label and the request's own label. Without it, a
    request that was never scored (hop 1 declared) could reach a non-compliant agent through a
    later hop whose label was lowered by declassification or propagated as NONPHI.
    """
    label, source, d = _decide(policy, ctx, detect, verify)
    if (policy.declared_sources and ctx.uses_request and ctx.hop > 1 and label is Label.NONPHI):
        if ctx.session_open:          # a request made with a record open is PHI by declaration (rule 3.2)
            return Label.PHI, LabelSource.DECLARED, None
        dq = detect(ctx.request_text)
        if policy.threshold(dq) is Label.PHI:
            return Label.PHI, LabelSource.INFERRED_REQUEST, dq
    return label, source, d


def _decide(policy: LabelPolicy, ctx: HopContext, detect: Callable[[str], Detection],
            verify: Callable[[str], Detection] | None) -> tuple[Label, LabelSource, Detection | None]:
    if policy.declared_sources and (ctx.record_access or (ctx.hop == 1 and ctx.session_open)):
        return Label.PHI, LabelSource.DECLARED, None
    if ctx.after_declassifier:
        d = (verify or detect)(ctx.hop_input)
        return policy.threshold(d), LabelSource.INFERRED_DECLASS, d
    if policy.redetect:
        d = detect(ctx.request_text if ctx.hop == 1 else ctx.hop_input)
        if policy.join_upstream and ctx.upstream is Label.PHI and policy.threshold(d) is Label.NONPHI:
            return Label.PHI, LabelSource.PROPAGATED, d
        return policy.threshold(d), LabelSource.INFERRED, d
    if ctx.hop == 1:
        d = detect(ctx.request_text)
        return policy.threshold(d), LabelSource.INFERRED, d
    if policy.propagate:
        if ctx.upstream is None:
            raise ValueError("upstream label missing for a propagated hop")
        return ctx.upstream, LabelSource.PROPAGATED, None
    raise ValueError(f"policy {policy.name} cannot label hop {ctx.hop}")
