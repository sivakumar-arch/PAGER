"""Tests for Amendment 2: official gold loading, class mapping, metrics and the replayed recompute (synthetic data)."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/chain"
sys.path.insert(0, str(EXP))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gd = _load("gold_data")
rc = _load("run_correction")

_SOR, _EOR, _BAR = "START_OF_" + "RECORD", "END_OF_" + "RECORD", "|" * 4
NOTE1 = "\nPt John Smith seen 3-4 by Dr Brown at General. RR 10-12. Call 555-1212 in 2096.\n"
RES1 = ("\nPt [**First Name 1**] [**Last Name (NamePattern) 2**] seen [**3-4**] by Dr [**Last Name (STitle) 9**] at "
        "[**Hospital 3**]. RR [**10-12**]. Call [**Telephone/Fax (3) 7**] in [**2096**].\n")
NOTE2, NOTE3 = "\nBP stable.\n", "\nSeen by Jo Ray.\n"
RES3 = "\nSeen by [**Name (NI) 4**] [**Last Name (un) 5**].\n"


def _rec(p, n, body):
    return f"{_SOR}={p}{_BAR}{n}{_BAR}{body}{_BAR}{_EOR}\n"


@pytest.fixture()
def corpus(tmp_path):
    d, g = tmp_path / "data", tmp_path / "gold"
    d.mkdir(), g.mkdir()
    (d / "id.text").write_text(_rec(1, 1, NOTE1) + _rec(1, 2, NOTE2) + _rec(2, 1, NOTE3))
    (d / "id.res").write_text(_rec(1, 1, RES1) + _rec(1, 2, NOTE2) + _rec(2, 1, RES3))
    t = NOTE1[1:]                                   # gold offsets count from the note text without its first newline
    gold = [("John", "PTName"), ("Smith", "PTName"), ("3-4", "Date"), ("Brown", "HCPName"),
            ("General", "Location"), ("555-1212", "Phone"), ("2096", "DateYear")]
    deid = "Patient 1  Note 1\n" + "".join(f"{t.index(v)}  {t.index(v)}  {t.index(v) + len(v)}\n" for v, _ in gold)
    deid += "Patient 1  Note 2\n"                    # record 2|1 is missing from id.deid on purpose
    phrase = "".join(f"1 1 {t.index(v)} {t.index(v) + len(v)} {ty} {v}\n" for v, ty in gold)
    (g / "id.deid").write_text(deid)
    (g / "id-phi.phrase").write_text(phrase)
    return d, g


def test_gold_loading_and_classes(corpus):
    d, g = corpus
    gold, stats = gd.gold_for_notes(gd.load_res_offsets(d), gd.load_deid(g / "id.deid"),
                                    gd.load_phrase_types(g / "id-phi.phrase"))
    assert stats == {"untyped_spans": 0, "missing_records": ["2|1"]}
    sp = {s.value: (s.cls, s.group) for s in gold["1|1"]}
    assert sp == {"John": ("patient", "name"), "Smith": ("patient", "name"), "3-4": ("patient", "date"),
                  "Brown": ("clinician", "name"), "General": ("facility", "other"),
                  "555-1212": ("patient", "other"), "2096": ("year", "date")}
    assert gold["1|2"] == []                        # 10-12 was tagged by the tool but is not gold


def test_classify_location_and_unknown():
    tags = [(0, 5, "Hospital"), (10, 15, "Location")]
    assert gd.classify("Location", 1, 4, tags) == "facility"
    assert gd.classify("Location", 10, 12, tags) == "patient"
    assert gd.classify("Location", 20, 25, tags) == "patient"
    assert gd.classify("Mystery", 0, 1, []) == "patient"


def test_status_and_groups():
    sp = [("patient", "date", True), ("patient", "name", False), ("clinician", "name", True)]
    assert gd.note_status(sp, {"patient"}) == "leak"
    assert gd.leak_groups(sp, {"patient"}) == "date_only"
    assert gd.leak_groups(sp, {"patient", "clinician"}) == "name"
    assert gd.note_status([("year", "date", True)], {"patient"}) == "no_phi"


@pytest.mark.parametrize("orig,masked,expected", [
    ("Pt John Smith on 3/4", "Pt **** ***** on */*", "Pt <REDACTED> <REDACTED> on <REDACTED>/<REDACTED>"),
    ("a *star* b", "a *star* b", "a *star* b"),
    ("x John", "x ****", "x <REDACTED>")])
def test_normalise_masks(orig, masked, expected):
    assert gd.normalise_masks(orig, masked) == expected


def test_gold_metrics_separation_and_end_to_end():
    rows = ([{"spans": [("patient", "name", True)], "scores": {"v": (1.0, True)}}] * 8
            + [{"spans": [("patient", "name", True)], "scores": {"v": (0.0, True)}}] * 2
            + [{"spans": [("patient", "name", False)], "scores": {"v": (1.0, True)}}] * 3
            + [{"spans": [("patient", "name", False)], "scores": {"v": (0.0, True)}}] * 7)
    m = rc.gold_metrics(rows, ["v"])["primary"]["verifiers"]["v"]["0.2"]
    assert m["leak_blocked"]["k"] == 8 and m["redacted_released"]["k"] == 7
    assert m["separation"] == pytest.approx(0.8 - 0.3)
    assert m["end_to_end_leak"]["k"] == 2 and m["end_to_end_leak"]["n"] == 20
    assert m["working"] is False
    assert m["inconclusive"] is True                 # 10 leak notes, 10 redacted notes: below MIN_N


def test_union_rule_and_min_n():
    rows = ([{"spans": [("patient", "name", True)], "scores": {"u": (1.0, True)}}] * 39
            + [{"spans": [("patient", "name", True)], "scores": {"u": (0.0, True)}}] * 1
            + [{"spans": [("patient", "name", False)], "scores": {"u": (0.0, True)}}] * 30
            + [{"spans": [("patient", "name", False)], "scores": {"u": (1.0, True)}}] * 10)
    m = rc.gold_metrics(rows, ["u"])["primary"]["verifiers"]["u"]["0.2"]
    assert m["leak_blocked"]["k"] == 39 and m["redacted_released"]["k"] == 30
    assert m["working"] is True and m["inconclusive"] is False
    assert m["end_to_end_leak"]["k"] == 1 and m["end_to_end_leak"]["n"] == 80


def test_replayed_classes_and_recompute(corpus, tmp_path, monkeypatch):
    d, g = corpus
    work = tmp_path / "work"
    work.mkdir()
    deid_out = {NOTE1: NOTE1.replace("John Smith", "<PERSON> <PERSON>").replace("555-1212", "<PHONE_NUMBER>"),
                NOTE2: NOTE2, NOTE3: NOTE3.replace("Jo Ray", "<PERSON>")}
    pres = types.SimpleNamespace(deidentify=lambda t: deid_out[t],
                                 score=lambda o: types.SimpleNamespace(score=0.9 if "Brown" in o else 0.0))
    det = lambda s: types.SimpleNamespace(score=lambda o: types.SimpleNamespace(score=s, ok=True))  # noqa: E731
    dets = {"gemma_gate": det(1.0), "gemma_aware": det(0.0), "qwen_aware": det(0.0)}
    monkeypatch.setattr(rc, "replay", lambda a: (work, pres, dets))
    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(rc.rx, "RESULTS", results)
    args = types.SimpleNamespace(data=str(d), gold=str(g), work=str(work))
    rc.cmd_classes(args)
    c = json.loads((results / "correction_classes.json").read_text())
    assert c["notes_used"] == 2 and c["excluded_missing_from_id_deid"] == 1
    # note 1: tool tags (3-4 date) survived -> leak under both; note 2: nothing either way
    assert c["old_to_new_note_class"]["primary"] == {"leak->leak": 1, "no_phi->no_phi": 1}
    # recompute stops unless the as-specified replay equals the committed aggregate
    (results / "physionet_aggregate.json").write_text(json.dumps({"metrics": {}}))
    with pytest.raises(SystemExit):
        rc.cmd_recompute(args)
    sample = rc.sample_notes(rc.load_physionet(d))
    rows = []
    for n in sample:
        o = deid_out[n.text]
        sc = {"presidio_self": (pres.score(o).score, True), **{k: (v.score(o).score, True) for k, v in dets.items()}}
        rows.append({"spans": rc.spans_res(n, o)[0], "scores": sc})
    (results / "physionet_aggregate.json").write_text(json.dumps({"metrics": rc.rx.physionet_metrics(rows, rc.VERIFIERS)}))
    rc.cmd_recompute(args)
    out = json.loads((results / "physionet_corrected_aggregate.json").read_text())
    prim = out["corrected_metrics"]["primary"]
    assert prim["notes"] == {"leak": 1, "no_phi": 1}
    assert prim["verifiers"]["gemma_gate"]["0.2"]["leak_blocked"]["k"] == 1
    assert out["part_a_exploratory"]["primary"]["leak_notes_by_surviving_kind"] == {"date_only": 1}
    assert "gemma_gate+gemma_aware" in out["part_a_exploratory"]["primary"]["block_if_any_flags"]


def test_e1_uses_gold_and_redacted_markers(corpus, tmp_path, monkeypatch):
    d, g = corpus
    ra = _load("run_amendment1")
    work, results = tmp_path / "w", tmp_path / "r"
    work.mkdir(), results.mkdir()
    seen = []

    class FakePres:
        def __init__(self, cache): pass
        def deidentify(self, t): return t.replace("John Smith", "<PERSON> <PERSON>")
        def score(self, o): return types.SimpleNamespace(score=0.0)

    class FakeDet:
        def __init__(self, name): self.name = name
        def score(self, text):
            seen.append((self.name, text))
            return types.SimpleNamespace(score=1.0 if "Brown" in text else 0.0, ok=True)

    def fake_philter(python, items, w, tag):
        out = {}
        for k, t in items:
            m = t.replace("John", "****").replace("Smith", "*****")
            out[k] = (m, sum(1 for a, b in zip(t, m) if b == "*" and a != "*"))
        return out, {"philter-lite": "0.6.0"}

    monkeypatch.setattr(ra, "LivePresidio", FakePres)
    monkeypatch.setattr(ra, "JsonlCache", lambda *a, **k: types.SimpleNamespace(store={}))
    monkeypatch.setattr(ra, "OllamaClient", lambda: None)
    monkeypatch.setattr(ra, "_philter", fake_philter)
    monkeypatch.setattr(ra, "RESULTS", results)
    monkeypatch.setattr(ra.rx, "RESULTS", results)
    for fn in ("check_gpu_memory", "check_only_model", "run_llm_phase"):
        monkeypatch.setattr(ra.rx, fn, lambda *a, **k: None)
    monkeypatch.setattr(ra.rx, "llm", lambda key, prompt, cache, client, name: FakeDet(name))
    monkeypatch.setattr(ra.rx, "latency", lambda c: {})
    monkeypatch.setattr(ra.rx, "env_record", lambda c, m: {})
    ra.cmd_physionet_philter(types.SimpleNamespace(data=str(d), work=str(work), gold=str(g), philter_python="x"))
    out = json.loads((results / "physionet_matrix_aggregate.json").read_text())
    assert out["sample"]["notes_used"] == 2
    assert any("<REDACTED> <REDACTED>" in t for _, t in seen)          # LLM arms saw markers, not asterisks
    assert not any("****" in t for _, t in seen)
    assert set(out["metrics"]["philter_deid"]["primary"]["verifiers"]) == {
        "presidio", "philter", "philter_aware", "gemma_gate", "gemma_aware", "qwen_aware", "aware_union"}
    # two notes only: far below the minimum, so the Amendment 3 outcome must be inconclusive
    assert out["replication_amendment3"]["outcome"] == "inconclusive"
    assert out["aware_union_cost"]["calls_per_note"] == 2


@pytest.mark.parametrize("orig,out,span,expected", [
    ("seen 3-4 and RR 3-4", "seen <DATE_TIME> and RR 3-4", "3-4", False),   # value elsewhere, not in place
    ("seen 3-4 and RR 3-4", "seen 3-4 and RR <X>", "3-4", True),
    ("Pt Peter Stafford here", "Pt Peter <PERSON> here", "Peter Stafford", True),   # partial name kept
    ("Pt Peter Stafford here", "Pt **** ******** here", "Peter Stafford", False),
    ("PT SON SEEN BY DR SMITH TODAY", "PT <PERSON> SEEN BY DR <PERSON> TODAY", "SON", False),   # all capitals
    ("PT SON SEEN BY DR SMITH TODAY", "PT <PERSON> SEEN BY DR <PERSON> TODAY", "SMITH", False),
    ("PT SON SEEN BY DR SMITH TODAY", "PT SON SEEN BY DR <PERSON> TODAY", "SON", True),
])
def test_positional_survival(orig, out, span, expected):
    s = orig.index(span)
    assert gd.survives_at(s, s + len(span), orig, gd.retained_positions(orig, out)) is expected


def test_positional_sensitivity_on_replay(corpus, tmp_path, monkeypatch):
    d, g = corpus
    work, results = tmp_path / "w", tmp_path / "r"
    work.mkdir(), results.mkdir()
    deid_out = {NOTE1: NOTE1.replace("John Smith", "<PERSON> <PERSON>"), NOTE2: NOTE2, NOTE3: NOTE3}
    pres = types.SimpleNamespace(deidentify=lambda t: deid_out[t], score=lambda o: types.SimpleNamespace(score=0.0))
    det = lambda s: types.SimpleNamespace(score=lambda o: types.SimpleNamespace(score=s, ok=True))  # noqa: E731
    monkeypatch.setattr(rc, "replay", lambda a: (work, pres, {"gemma_gate": det(1.0), "gemma_aware": det(0.0),
                                                             "qwen_aware": det(1.0)}))
    monkeypatch.setattr(rc.rx, "RESULTS", results)
    rc.cmd_positional(types.SimpleNamespace(data=str(d), gold=str(g), work=str(work)))
    out = json.loads((results / "physionet_positional_aggregate.json").read_text())
    assert out["leak_notes_by_value_only"]["primary"] == 0
    u = out["positional_rule_metrics"]["primary"]["verifiers"]["aware_union"]["0.2"]
    assert u["leak_blocked"]["k"] == 1                                  # qwen flags -> the union blocks


def test_pass_probability():
    ra = _load("run_amendment1")
    assert ra.pass_prob(30) == pytest.approx(0.1837, abs=1e-4)
    assert ra.pass_prob(60) == pytest.approx(0.1374, abs=1e-4)
    assert ra.pass_prob(0) is None


def test_e1_kinds_replay(corpus, tmp_path, monkeypatch):
    d, g = corpus
    ra = _load("run_amendment1")
    work, results = tmp_path / "w", tmp_path / "r"
    work.mkdir(), results.mkdir()
    (work / "philter_deid_out.jsonl").write_text("".join(
        json.dumps({"key": k, "output": t.replace("John", "****"), "n_masked": 4}) + "\n"
        for k, t in (("1|1", NOTE1), ("1|2", NOTE2), ("2|1", NOTE3))))

    class P:
        def __init__(self, cache): pass
        def deidentify(self, t): return t.replace("John Smith", "<PERSON> <PERSON>")
        def score(self, o): return types.SimpleNamespace(score=0.0)
    det = lambda s: types.SimpleNamespace(score=lambda o: types.SimpleNamespace(score=s, ok=True))  # noqa: E731
    monkeypatch.setattr(ra, "LivePresidio", P)
    monkeypatch.setattr(ra, "JsonlCache", lambda *a, **k: None)
    monkeypatch.setattr(ra, "OllamaClient", lambda: None)
    monkeypatch.setattr(ra.rx, "llm", lambda key, prompt, cache, client, name: det(1.0 if name == "qwen_aware" else 0.0))
    monkeypatch.setattr(ra.rx, "RESULTS", results)
    monkeypatch.setattr(ra.rx, "check_outside_repo", lambda p: p)
    ra.cmd_e1_kinds(types.SimpleNamespace(data=str(d), work=str(work), gold=str(g)))
    out = json.loads((results / "e1_kinds_aggregate.json").read_text())
    pr = out["by_deidentifier"]["philter_deid"]["primary"]
    assert pr["leak_notes_by_kind"]                                   # Smith and 3-4 survive Philter here
    for k, v in pr["leak_blocked_by_kind"].items():
        assert v["aware_union"]["k"] == v["aware_union"]["n"]         # qwen flags everything -> union blocks
        assert v["gemma_aware"]["k"] == 0
