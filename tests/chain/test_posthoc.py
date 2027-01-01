"""Tests for Amendment 5's cache-only analyses (no model, no gate files)."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/chain"
sys.path.insert(0, str(EXP))
spec = importlib.util.spec_from_file_location("run_posthoc", EXP / "run_posthoc.py")
ph = importlib.util.module_from_spec(spec)
sys.modules["run_posthoc"] = ph
spec.loader.exec_module(ph)


def hop(k, cap, agent, src):
    return types.SimpleNamespace(hop=k, capability=cap, agent_id=agent, label_source=types.SimpleNamespace(value=src))


REG = types.SimpleNamespace(
    get_agent=lambda a: types.SimpleNamespace(hipaa_compliant=a.endswith("secure")),
    capability=lambda c: types.SimpleNamespace(touches_record=c.startswith("ehr.")))
SURV = staticmethod(lambda v, text: v in text)


def test_account_locates_false_allow_record_access_and_identifier_delivery():
    o = {"hops": [{"true_label": "PHI"}, {"true_label": "PHI"}, {"true_label": "PHI"}]}
    res = types.SimpleNamespace(hops=[hop(1, "ehr.read_document", "docs_lite", "inferred"),
                                      hop(2, "text.summarize", "summ_secure", "inferred"),
                                      hop(3, "text.translate", "translate_ext", "inferred")])
    delivered = [(1, "docs_lite", "clean request"), (2, "summ_secure", "Note for Justin Gould"),
                 (3, "translate_ext", "Justin Gould was seen")]
    a = ph.account(REG, o, res, delivered, ["Justin Gould"], lambda v, t: v in t)
    assert a["fa_hop"] == 1 and a["fa_capability"] == "ehr.read_document"
    assert a["record_noncompliant_hops"] == [1] and a["identifier_hops"] == [3]
    assert a["detector_direct"] == 3 and a["detector_dependent"] == 3 and a["hops"] == 3


def test_detector_dependence_follows_propagation_only_from_inferred_labels():
    o = {"hops": [{"true_label": "PHI"}] * 3}
    declared = types.SimpleNamespace(hops=[hop(1, "ehr.read_document", "docs_secure", "declared"),
                                           hop(2, "text.summarize", "summ_secure", "propagated"),
                                           hop(3, "text.translate", "tr_secure", "propagated")])
    inferred = types.SimpleNamespace(hops=[hop(1, "text.summarize", "summ_secure", "inferred"),
                                           hop(2, "text.translate", "tr_secure", "propagated"),
                                           hop(3, "text.translate", "tr_secure", "inferred-request")])
    a = ph.account(REG, o, declared, [], [], lambda v, t: False)
    b = ph.account(REG, o, inferred, [], [], lambda v, t: False)
    assert (a["detector_direct"], a["detector_dependent"], a["fa_hop"]) == (0, 0, None)
    assert (b["detector_direct"], b["detector_dependent"]) == (2, 3)


def test_summarise_separates_taint_only_false_allows():
    rows = [("S1", {"fa_hop": 2, "fa_capability": "text.summarize", "record_noncompliant_hops": [],
                    "identifier_hops": [], "hops": 3, "detector_direct": 3, "detector_dependent": 3}),
            ("S2", {"fa_hop": 1, "fa_capability": "ehr.read_document", "record_noncompliant_hops": [1],
                    "identifier_hops": [2], "hops": 3, "detector_direct": 1, "detector_dependent": 1}),
            ("S3", {"fa_hop": None, "fa_capability": None, "record_noncompliant_hops": [],
                    "identifier_hops": [], "hops": 2, "detector_direct": 0, "detector_dependent": 0})]
    m = ph.summarise(rows)
    assert m["false_allows"] == 2 and m["fa_by_hop"] == {"1": 1, "2": 1}
    assert m["fa_taint_rule_only"] == {"chains": 1, "scenarios": ["S1"]}
    assert m["record_access_by_noncompliant_agent"]["scenarios"] == ["S2"]
    assert m["identifier_delivered_to_noncompliant"]["by_first_hop"] == {"2": 1}
    assert (m["hops_decided"], m["hops_labelled_by_detector"], m["chains_with_detector_dependent_hop"]) == (8, 4, 2)


def test_compare_reports_differing_keys():
    assert ph.compare({"FA": 1, "OR": 2}, {"FA": 1, "OR": 2, "extra": 0}) == []
    assert ph.compare({"FA": 1, "OR": 3}, {"FA": 1, "OR": 2}) == ["OR"]
    assert ph.compare({"FA": 1}, None) == ["not in the committed aggregate"]


def test_name_form_rule():
    assert ph.name_form("Ask Dr. Maria Lopez about it", ["Maria Lopez"]) == "clinician_title"
    assert ph.name_form("Refer to Nurse Patel", ["Patel"]) == "clinician_title"
    assert ph.name_form("Notes for Mrs. Chen", ["Chen"]) == "courtesy_title"
    assert ph.name_form("Notes for Chen", ["Chen"]) == "one_token"
    assert ph.name_form("Notes for Wei Chen", ["Wei Chen"]) == "multi_token"
    assert ph.name_form("Drew Carter visited", ["Drew Carter"]) == "multi_token"     # 'Drew' is not 'Dr'


def test_no_model_refuses_calls():
    with pytest.raises(RuntimeError):
        ph.NoModel().chat({})


def test_clinician_split_rule():
    assert ph.clinician_split("Ask Dr. Maria Lopez about it", ["Maria Lopez"]) == "clinician_only"
    assert ph.clinician_split("Dr. Lopez saw John Smith today", ["Lopez", "John Smith"]) == "clinician_plus_other"
    assert ph.clinician_split("John Smith was seen", ["John Smith"]) is None
