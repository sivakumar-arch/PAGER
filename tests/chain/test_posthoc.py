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


# ---------------------------------------------------------------- Amendment 5, 5.8 (threshold rerun)

def test_tau_variant_renames_and_changes_only_the_threshold():
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Pol:
        name: str
        tau: float
        propagate: bool = True

    v = ph.tau_variant(Pol("PROP", 0.5), 0.2)
    assert (v.name, v.tau, v.propagate) == ("PROP@0.2", 0.2, True)


def test_direction_check_flags_a_false_allow_found_only_at_the_lower_threshold():
    acct = lambda fa: {"accounting": {"fa_scenarios": fa}}                      # noqa: E731
    ok = {"SRC": acct([]), "PROP": acct(["A01", "A02"]), "PROP@0.2": acct(["A01"])}
    assert ph.direction_check(ok, 0.2) == []
    bad = {"PROP": acct(["A01"]), "PROP@0.2": acct(["A01", "C03"])}
    assert ph.direction_check(bad, 0.2) == ["PROP@0.2: false allows absent at the committed threshold: ['C03']"]
    missing = {"PROP@0.2": acct([])}
    assert ph.direction_check(missing, 0.2) == ["PROP@0.2: no pair to compare (not computed)"]


def test_account_counts_unparseable_answers_and_label_sources():
    o = {"hops": [{"true_label": "PHI"}, {"true_label": "PHI"}]}
    h1 = hop(1, "text.summarize", "summ_secure", "inferred")
    h1.detection_ok = False
    res = types.SimpleNamespace(hops=[h1, hop(2, "text.translate", "translate_secure", "propagated")])
    a = ph.account(REG, o, res, [], [], lambda v, t: v in t)
    assert a["unparseable"] == 1 and a["label_sources"] == {"inferred": 1, "propagated": 1}
    s = ph.summarise([("X01", a)])
    assert s["hops_unparseable_scored_phi"] == 1 and s["fa_scenarios"] == []
    assert s["label_sources"] == {"inferred": 1, "propagated": 1}


def test_llm_parse_counts_counts_failures_after_retry_and_retries():
    from src.pager_chain.live import sha

    class Det:
        def __init__(self):
            self.cache = types.SimpleNamespace(store={})
            for text, attempts in (("a", 1), ("b", 2), ("c", 2)):
                self.cache.store[sha(self.key_material(text))] = {"attempts": [{}] * attempts}

        def key_material(self, text):
            return {"values": {"text": text}}

        def score(self, text):
            return types.SimpleNamespace(ok=text != "c")

    assert ph.llm_parse_counts(Det(), ["a", "b", "c"]) == {"texts": 3, "unparseable_scored_phi": 1, "needed_retry": 2}


# ---------------------------------------------------------------- Amendment 5, 5.10 (identifier lists; synthetic strings only)

def _tok_survives(value, text):
    import re
    v, t = re.findall(r"[a-z0-9]+", value.lower()), re.findall(r"[a-z0-9]+", text.lower())
    return bool(v) and any(t[i:i + len(v)] == v for i in range(len(t) - len(v) + 1))


def test_marker_items_are_placeholders_tags_and_asterisks_only():
    assert ph.is_marker_item("<PERSON>") and ph.is_marker_item("<REDACTED>") and ph.is_marker_item("***")
    assert ph.is_marker_item("[NAME]") and ph.is_marker_item("<DATE_TIME>, <PERSON>")
    assert not ph.is_marker_item("<PERSON> Avery") and not ph.is_marker_item("Dr. Quill")


def test_names_matches_in_both_directions_with_a_minimum_length():
    s = _tok_survives
    assert ph.names("Jordan Avery", "Avery", s)            # the value inside the listed string
    assert ph.names("Avery", "Jordan Avery", s)            # part of the value listed (3+ characters)
    assert not ph.names("Jo", "Jordan Avery", s)           # too short to count in that direction
    assert not ph.names("Avery", "A", s)                   # one-character values never count
    assert not ph.names("the clinic", "Jordan Avery", s)


def test_classify_blocked_follows_the_fixed_order():
    s = _tok_survives
    assert ph.classify_blocked(["Avery", "<PERSON>"], ["Jordan Avery"], ["Dr. Quill"], s) == "a_patient_span"
    assert ph.classify_blocked(["Quill"], ["Jordan Avery"], ["Dr. Quill"], s) == "b_other_annotated_span"
    assert ph.classify_blocked([], ["Jordan Avery"], [], s) == "e_empty"
    assert ph.classify_blocked(["<PERSON>", "***"], [], [], s) == "c_markers_only"
    assert ph.classify_blocked(["ward 4"], [], [], s) == "d_other_strings"


def test_classify_control_and_clinician_title():
    s = _tok_survives
    assert ph.classify_control(["the patient"], s) == "filler_listed"
    assert ph.classify_control(["patient"], s) == "filler_listed"
    assert ph.classify_control(["blood pressure"], s) == "other_string"
    assert ph.classify_control([], s) == "empty"
    assert ph.is_clinician_titled("seen by Dr. Quill today", "Quill")
    assert not ph.is_clinician_titled("Jordan Avery was seen", "Jordan Avery")


def test_listed_identifiers_reads_the_recorded_list():
    from src.pager_chain.live import sha

    class Det:
        def key_material(self, text):
            return {"values": {"text": text}}

        def __init__(self):
            self.cache = types.SimpleNamespace(store={
                sha(self.key_material("t1")): {"attempts": [{"content": '{"phi": true, "p_phi": 0.9, "identifiers": ["X1"]}'}]},
                sha(self.key_material("t2")): {"attempts": [{"content": "not json"}]}})

    d = Det()
    assert ph.listed_identifiers(d, "t1") == ["X1"]
    assert ph.listed_identifiers(d, "t2") is None and ph.listed_identifiers(d, "t3") is None
