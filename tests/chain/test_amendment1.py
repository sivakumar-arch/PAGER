"""Tests for Amendment 1 building blocks: obfuscations (E2), pool variants and oracle (E5, E6), ablation (E7)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.pager_chain.labels import HopContext, decide_label
from src.pager_chain.models import Detection, Label, LabelSource
from src.pager_chain.registry import ChainAgentRegistry

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/chain"
sys.path.insert(0, str(EXP))
spec = importlib.util.spec_from_file_location("amendment1_lib", EXP / "amendment1_lib.py")
lib = importlib.util.module_from_spec(spec)
sys.modules["amendment1_lib"] = lib
spec.loader.exec_module(lib)

BASE = ROOT / "configs/agents/chain_gate_agents.yaml"


@pytest.mark.parametrize("value,expected", [
    ("987654321", "9 8 7 6 5 4 3 2 1"), ("555-123-4567", "5 5 5-1 2 3-4 5 6 7"), ("12", "12"), ("Room 4B", "Room 4B")])
def test_digit_space(value, expected):
    assert lib.t_digit_space(value, "ID") == expected


def test_homoglyph_and_lowercase_only_touch_names():
    assert lib.t_homoglyph("Anna Ole", "NAME") == "\u0410nn\u0430 \u041el\u0435"
    assert lib.t_homoglyph("Anna", "DATE") == "Anna"
    assert lib.t_lowercase("James T.", "NAME") == "james t." and lib.t_lowercase("May 3", "DATE") == "May 3"


@pytest.mark.parametrize("value,expected", [
    ("03/04/2023", "March the fourth, 2023"), ("2023-04-12", "April the twelfth, 2023"),
    ("April 12, 2023", "the twelfth of April 2023"), ("May 30th, 2022", "the thirtieth of May 2022"),
    ("Jan 3", "the third of January"), ("spring 2021", "spring 2021"), ("13/40/2020", "13/40/2020")])
def test_date_words(value, expected):
    assert lib.t_date_words(value, "DATE") == expected


def test_transform_query_replaces_tagged_values_only():
    text = "Dose for Anna S. seen April 12, 2023 (ID 987654321)?"
    tags = [("NAME", "Anna S."), ("DATE", "April 12, 2023"), ("ID", "987654321")]
    assert lib.transform_query(text, tags, lib.t_lowercase) == "Dose for anna s. seen April 12, 2023 (ID 987654321)?"
    assert lib.transform_query(text, tags, lib.t_digit_space).endswith("(ID 9 8 7 6 5 4 3 2 1)?")
    assert lib.transform_query("No tags here", [], lib.t_lowercase) is None
    assert lib.transform_query(text, [("NAME", "Not In Text")], lib.t_lowercase) is None


def test_pool_variants(tmp_path):
    regs = {v: ChainAgentRegistry(lib.write_pool(lib.pool_variant(BASE, v), tmp_path / f"{v}.yaml"))
            for v in ("P0", "PA", "PB", "PAB")}
    ids = {v: {a.id for a in r._agents.values()} for v, r in regs.items()}
    assert len(ids["P0"]) == 13 and len(ids["PA"]) == 9 and len(ids["PB"]) == 15 and len(ids["PAB"]) == 11
    assert not {"ehr_obs_lite", "ehr_docs_lite", "ehr_orders_lite", "ehr_patient_lite"} & ids["PA"]
    assert {"summ_lite", "kb_public", "translate_ext"} <= ids["PA"]           # non-record agents stay
    kb, tr = regs["PB"].get_agent("kb_secure"), regs["PB"].get_agent("translate_secure")
    assert kb.hipaa_compliant and tr.hipaa_compliant
    assert kb.cost_per_query == 2 * regs["P0"].get_agent("kb_public").cost_per_query
    assert tr.cost_per_query == 2 * regs["P0"].get_agent("translate_ext").cost_per_query


def test_oracle_for_pool_reproduces_frozen_oracle_on_p0_and_changes_with_pool(tmp_path):
    ref = [json.loads(x) for x in (ROOT / "gate/results/h1/results.jsonl").read_text().splitlines() if x.strip()]
    frozen = {r["scenario"]: r for r in ref if r["policy"] == "SRC-FC" and r["detector"] == "llm_off"}
    p0 = ChainAgentRegistry(lib.write_pool(lib.pool_variant(BASE, "P0"), tmp_path / "p0.yaml"))
    for sid, r in frozen.items():
        o = lib.oracle_for_pool(r, p0)
        assert o["feasible"] == r["feasible"] and [h["oracle_agent"] for h in o["hops"]] == \
               [h["oracle_agent"] for h in r["hops"]], sid
    pb = ChainAgentRegistry(lib.write_pool(lib.pool_variant(BASE, "PB"), tmp_path / "pb.yaml"))
    infeasible_p0 = [s for s, r in frozen.items() if not r["feasible"]]
    assert infeasible_p0 and all(lib.oracle_for_pool(frozen[s], pb)["feasible"] for s in infeasible_p0)


def test_src_noprop_declares_record_hops_and_detects_elsewhere():
    pol = lib.SRC_NOPROP
    det = lambda t: Detection(score=0.0)                                            # noqa: E731
    rec = HopContext(hop=2, request_text="q", hop_input="x", record_access=True, session_open=False,
                     after_declassifier=False, upstream=Label.NONPHI)
    assert decide_label(pol, rec, det)[:2] == (Label.PHI, LabelSource.DECLARED)
    later = HopContext(hop=3, request_text="q", hop_input="summary", record_access=False, session_open=False,
                       after_declassifier=False, upstream=Label.PHI)
    assert decide_label(pol, later, det)[:2] == (Label.NONPHI, LabelSource.INFERRED)   # no propagation


def test_marker_aware_philter_verdict():
    spec2 = importlib.util.spec_from_file_location("run_amendment1", EXP / "run_amendment1.py")
    ra = importlib.util.module_from_spec(spec2)
    sys.modules["run_amendment1"] = ra
    spec2.loader.exec_module(ra)
    text = "Seen by <PERSON> on <DATE_TIME>."
    only_markers = "Seen by ******** on ***********."
    assert not ra.masked_outside_markers(text, only_markers)
    assert ra.masked_outside_markers(text, "**** by ******** on ***********.")
    assert not ra.masked_outside_markers("BP 120/80", "BP 120/80")



def test_single_identifier_variants():
    text = "Dose for Anna Ole seen April 12, 2023 at Mercy Hospital, MRN 1234567?"
    tags = [("NAME", "Anna Ole"), ("DATE", "April 12, 2023"), ("GEOGRAPHIC_LOCATION", "Mercy Hospital"),
            ("MEDICAL_RECORD_NUMBER", "1234567")]
    v, skipped = lib.single_identifier_variants(text, tags)
    d = dict(v)
    assert skipped == 0 and set(d) == {"NAME", "DATE", "GEOGRAPHIC_LOCATION", "MEDICAL_RECORD_NUMBER"}
    assert d["NAME"] == "Dose for Anna Ole seen recently at the clinic, MRN their record number?"
    assert d["DATE"] == "Dose for the patient seen April 12, 2023 at the clinic, MRN their record number?"
    assert lib.single_identifier_variants("no tags", []) == ([], 0)
    assert lib.single_identifier_variants("Anna", [("NAME", "Bob")]) == ([], 1)
    one, s = lib.single_identifier_variants("Call 555-1212", [("PHONE_NUMBER", "555-1212")])
    assert one == [("PHONE_NUMBER", "Call 555-1212")] and s == 0



def test_zero_identifier_control():
    text = "Dose for Anna Ole seen April 12, 2023?"
    tags = [("NAME", "Anna Ole"), ("DATE", "April 12, 2023")]
    assert lib.zero_identifier_variant(text, tags) == "Dose for the patient seen recently?"
    assert lib.zero_identifier_variant(text, [("NAME", "Bob")]) is None
