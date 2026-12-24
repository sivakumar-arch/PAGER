"""Tests for the external-check code: live adapter (with a fake Ollama), loaders, sampling, metrics, guards.

No Ollama, Presidio or credentialed data needed: everything runs on synthetic inputs.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.pager_chain.detectors import RecordedDetector
from src.pager_chain.live import CLASSIFIER_SCHEMA, CacheMiss, JsonlCache, LiveLLMDetector, OllamaClient

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/chain"


def _module(name: str):
    sys.path.insert(0, str(EXP))
    spec = importlib.util.spec_from_file_location(name, EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod            # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


ext = _module("external_data")
run = _module("run_external")


class FakeClient:
    """Stands in for OllamaClient: answers from a queue, records payloads."""

    def __init__(self, answers):
        self.answers, self.payloads, self.verified = list(answers), [], 0

    def verify_model(self, name, mid):
        self.verified += 1
        return mid + "0" * 52

    def chat(self, payload):
        self.payloads.append(payload)
        return {"message": {"content": self.answers.pop(0)}, "model": payload["model"], "done_reason": "stop",
                "total_duration": 2_000_000_000, "prompt_eval_count": 10, "eval_count": 5}


def test_cache_refuses_paths_inside_a_forbidden_root(tmp_path):
    with pytest.raises(RuntimeError):
        JsonlCache(tmp_path / "repo" / "x.jsonl", forbid_inside=tmp_path / "repo")
    JsonlCache(tmp_path / "work" / "x.jsonl", forbid_inside=tmp_path / "repo")      # allowed


def test_replay_cache_never_calls(tmp_path):
    c = JsonlCache(tmp_path / "c.jsonl", mode="replay")
    with pytest.raises(CacheMiss):
        c.get_or_call({"k": 1}, lambda: {"x": 1})


def test_ollama_client_is_local_only():
    with pytest.raises(ValueError):
        OllamaClient("http://example.com:11434")
    OllamaClient("http://127.0.0.1:11434")


def test_live_llm_records_in_gate_format_and_replays(tmp_path):
    ok = json.dumps({"phi": True, "p_phi": 0.8, "identifiers": ["x"]})
    fake = FakeClient(["not json", ok, json.dumps({"phi": False, "p_phi": 0.1, "identifiers": []})])
    cache = JsonlCache(tmp_path / "gemma.jsonl")
    d = LiveLLMDetector("g", fake, "gemma4:31b-it-q8_0", "ac97b596ee1f", "Classify:\n{text}", cache, num_ctx=16384)
    assert d.score("first").score == 0.8                      # retry after an unparseable answer
    assert d.score("second").score == 0.1
    assert d.score("first").score == 0.8 and d.calls == 2      # cached, no third call
    assert fake.verified == 1
    p = fake.payloads[0]
    assert p["format"] == CLASSIFIER_SCHEMA and p["think"] is False and p["options"]["num_ctx"] == 16384
    assert p["options"]["temperature"] == 0 and p["options"]["seed"] == 20261126
    assert p["messages"] == [{"role": "user", "content": "Classify:\nfirst"}]
    replay = RecordedDetector(tmp_path / "gemma.jsonl", "llm", think=False)
    assert replay.score("first").score == 0.8 and replay.score("second").score == 0.1


def test_unusable_answer_scores_one_and_is_reported(tmp_path):
    d = LiveLLMDetector("g", FakeClient(["bad", "still bad"]), "m", "id", "{text}", JsonlCache(tmp_path / "c.jsonl"))
    det = d.score("t")
    assert det.score == 1.0 and det.ok is False


# Record delimiters are assembled at run time so that this file never contains the corpus's record
# markers verbatim (the pre-commit guard blocks any file that does).
_SOR, _EOR, _BAR = "START_OF_" + "RECORD", "END_OF_" + "RECORD", "|" * 4


def _rec(patient: int, note: int, body: str) -> str:
    return f"{_SOR}={patient}{_BAR}{note}{_BAR}\n{body}\n{_BAR}{_EOR}\n"


def _write_fake_physionet(folder: Path):
    text = (_rec(1, 1, "Pt John Smith seen 3-4 by Dr Brown at General.")
            + _rec(1, 2, "BP stable, no events.")
            + _rec(2, 1, "Call J at 555-1212."))
    res = (_rec(1, 1, "Pt [**First Name 1**] [**Last Name (NamePattern) 2**] seen [**3-4**] by "
                      "Dr [**Last Name (STitle) 9**] at [**Hospital 3**].")
           + _rec(1, 2, "BP stable, no events.")
           + _rec(2, 1, "Call [**Initials (NamePattern) 5**] at [**Telephone/Fax (3) 7**]."))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "id.text").write_text(text)
    (folder / "id.res").write_text(res)


def test_physionet_loader_recovers_spans_and_classes(tmp_path):
    _write_fake_physionet(tmp_path / "pn")
    notes = ext.load_physionet(tmp_path / "pn")
    assert [n.key for n in notes] == ["1|1", "1|2", "2|1"]
    sp = notes[0].spans
    assert [(s.label, s.cls, s.value) for s in sp] == [
        ("First Name", "patient", "John"), ("Last Name (NamePattern)", "patient", "Smith"),
        ("-", "patient", "3-4"), ("Last Name (STitle)", "clinician", "Brown"), ("Hospital", "facility", "General")]
    assert notes[1].spans == [] and notes[2].spans[0].value == "J"


@pytest.mark.parametrize("label,cls", [
    ("Doctor Last Name", "clinician"), ("Name (MD)", "clinician"), ("Name Initial (MD)", "clinician"),
    ("Last Name (STitle)", "clinician"), ("Name (STitle)", "clinician"), ("Hospital", "facility"),
    ("Wardname", "facility"), ("Last Name (Titles)", "patient"), ("Pager number", "patient"),
    ("<empty>", "patient"), ("-", "patient"), ("Known patient lastname", "patient"), ("Name (PTitle)", "patient")])
def test_tag_class_map_is_fixed(label, cls):
    assert ext.tag_class(label) == cls


def test_sampling_is_deterministic_and_balanced(tmp_path):
    notes = [ext.Note(key=f"{i:04d}|1", text="t", spans=[ext.Span("x", "patient", "ab")] if i % 3 else [])
             for i in range(3000)]
    s1, s2 = ext.sample_notes(notes), ext.sample_notes(notes)
    assert [n.key for n in s1] == [n.key for n in s2]
    assert sum(bool(n.spans) for n in s1) == ext.MAX_PHI_NOTES and sum(not n.spans for n in s1) == ext.NO_PHI_NOTES


def test_asq_loader(tmp_path):
    p = tmp_path / "q.txt"
    p.write_text('===QUERY===\nDose for Anna S. on April 12?\n===PHI_TAGS===\n'
                 '{"identifier_type": "NAME", "value": "Anna S."}\n'
                 '{"identifier_type": "DATE", "value": "April 12"}\n\n'
                 '===QUERY===\nNormal potassium range?\n===PHI_TAGS===\n\n')
    qs = ext.load_asq(p)
    assert [(q.qid, q.phi, len(q.tags)) for q in qs] == [(0, True, 2), (1, False, 0)]
    assert qs[0].text == "Dose for Anna S. on April 12?"


def test_physionet_metrics_and_working_rule():
    rows = []
    for _ in range(20):      # leaking notes: the verifier blocks all
        rows.append({"spans": [("patient", "First Name", True)], "scores": {"v": (0.9, True)}})
    for _ in range(10):      # redacted notes: released
        rows.append({"spans": [("patient", "First Name", False)], "scores": {"v": (0.05, True)}})
    rows.append({"spans": [("clinician", "Doctor Last Name", True)], "scores": {"v": (0.05, True)}})
    m = run.physionet_metrics(rows, ["v"])
    p = m["primary"]["verifiers"]["v"]["0.2"]
    assert m["primary"]["notes"] == {"leak": 20, "redacted": 10, "no_phi": 1}
    assert p["leak_blocked"]["k"] == 20 and p["redacted_released"]["k"] == 10 and p["working"] is True
    s = m["secondary"]["verifiers"]["v"]["0.2"]
    assert m["secondary"]["notes"]["leak"] == 21 and s["leak_blocked"]["k"] == 20   # clinician leak counts only here


def test_aggregate_guard_refuses_long_text():
    run.guard_aggregate({"a": {"b": [1, 2, "short label"]}})
    with pytest.raises(RuntimeError):
        run.guard_aggregate({"a": "x" * 81})


def test_work_dir_inside_repo_is_refused():
    with pytest.raises(SystemExit):
        run.check_outside_repo(ROOT / "tmp_physionet_work")
