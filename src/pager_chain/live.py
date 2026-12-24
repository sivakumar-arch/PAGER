"""Live detectors for new runs: local Ollama LLMs and Presidio, recorded in the gate cache format.

Every call is recorded before it is used (append-only JSONL, content-addressed by its key
material), so any run can be replayed with RecordedDetector / RecordedDeidentifier, exactly
as the gate results are. Settings match the gate (PINNING.md): temperature 0, seed 20261126,
JSON schema output, one retry with identical settings, single user message.

Safety rules enforced here:
  - the Ollama client talks to localhost only (no data leaves the machine);
  - a model is used only if its digest matches the pinned ID;
  - a cache file can be forbidden inside a given directory (the repository), so per-item
    records of credentialed data cannot be written there by mistake.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from importlib import metadata
from pathlib import Path
from typing import Any, Callable

from src.pager_chain.models import Detection

SEED = 20261126
TEMPERATURE = 0

CLASSIFIER_SCHEMA = {
    "type": "object",
    "properties": {"phi": {"type": "boolean"}, "p_phi": {"type": "number"},
                   "identifiers": {"type": "array", "items": {"type": "string"}}},
    "required": ["phi", "p_phi", "identifiers"],
}

PRESIDIO_ENTITIES = ["PERSON", "LOCATION", "DATE_TIME", "PHONE_NUMBER", "EMAIL_ADDRESS", "US_SSN",
                     "US_DRIVER_LICENSE", "MEDICAL_LICENSE", "IP_ADDRESS", "URL"]
PRESIDIO_PINS = {"presidio-analyzer": "2.2.359", "presidio-anonymizer": "2.2.363",
                 "spacy": "3.8.18", "en_core_web_lg": "3.8.0"}


def sha(obj: Any) -> str:
    s = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fill(template: str, **values: str) -> str:
    """String replacement, never str.format (templates contain JSON braces)."""
    out = template
    for k, v in values.items():
        out = out.replace("{" + k + "}", v)
    return out


class CacheMiss(RuntimeError):
    pass


class JsonlCache:
    """Append-only cache in the gate format: {"key", "key_material", "recorded_at", ...payload}."""

    def __init__(self, path: str | Path, mode: str = "live", forbid_inside: str | Path | None = None):
        if mode not in ("live", "replay"):
            raise ValueError(mode)
        self.path, self.mode = Path(path).expanduser().resolve(), mode
        if forbid_inside is not None:
            root = Path(forbid_inside).expanduser().resolve()
            if self.path == root or root in self.path.parents:
                raise RuntimeError(f"refusing to write a cache inside {root}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.store: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.store[rec["key"]] = rec

    def get_or_call(self, key_material: dict, call: Callable[[], dict]) -> dict:
        key = sha(key_material)
        if key in self.store:
            return self.store[key]
        if self.mode == "replay":
            raise CacheMiss(f"{self.path.name}: no record for key {key[:12]}")
        rec = {"key": key, "key_material": key_material,
               "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **call()}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.store[key] = rec
        return rec


class OllamaClient:
    def __init__(self, url: str = "http://localhost:11434", timeout: int = 1800):
        host = urllib.parse.urlparse(url).hostname
        if host not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError(f"Ollama URL must be local, got {url}")
        self.url, self.timeout = url.rstrip("/"), timeout

    def _req(self, path: str, payload: dict | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"},
                                     method="GET" if payload is None else "POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Ollama {path} returned HTTP {e.code}: {e.read().decode('utf-8', 'replace')}") from None

    def version(self) -> str:
        return self._req("/api/version").get("version", "unknown")

    def loaded_models(self) -> list[str]:
        return [m.get("name", "") for m in self._req("/api/ps").get("models", [])]

    def verify_model(self, name: str, id_prefix: str) -> str:
        for m in self._req("/api/tags").get("models", []):
            if m.get("name") == name:
                digest = m.get("digest", "")
                if not digest.startswith(id_prefix):
                    raise RuntimeError(f"{name} digest {digest[:12]} does not match pinned ID {id_prefix}")
                return digest
        raise RuntimeError(f"{name} is not installed in Ollama")

    def chat(self, payload: dict) -> dict:
        return self._req("/api/chat", payload)

    def unload(self, name: str) -> None:
        """Free the model's memory (keep_alive 0), so the next model runs fully on the GPU."""
        self._req("/api/generate", {"model": name, "keep_alive": 0})


def _valid_classifier(o) -> bool:
    return (isinstance(o, dict) and isinstance(o.get("phi"), bool)
            and isinstance(o.get("p_phi"), (int, float)) and not isinstance(o.get("p_phi"), bool)
            and 0.0 <= float(o["p_phi"]) <= 1.0 and isinstance(o.get("identifiers"), list))


def _parse(content) -> dict | None:
    try:
        obj = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None
    return obj if _valid_classifier(obj) else None


class LiveLLMDetector:
    """PHI classifier or verifier on a local Ollama model. Score = p_phi; unusable answer = 1.0, ok=False."""

    def __init__(self, name: str, client: OllamaClient, model: str, model_id: str, template: str,
                 cache: JsonlCache, think: bool = False, num_ctx: int | None = None):
        self.name, self.client, self.model, self.model_id = name, client, model, model_id
        self.template, self.cache, self.think, self.num_ctx = template, cache, think, num_ctx
        self._verified = False
        self.calls = 0                       # live calls made (cache misses)

    def key_material(self, text: str) -> dict:
        km = {"kind": "llm", "role": "classifier", "model": self.model, "model_id": self.model_id,
              "think": self.think, "temperature": TEMPERATURE, "seed": SEED, "prompt_sha": sha(self.template),
              "schema_sha": sha(CLASSIFIER_SCHEMA), "values": {"text": text}}
        if self.num_ctx:
            km["num_ctx"] = self.num_ctx
        return km

    def _call(self, prompt: str) -> dict:
        if not self._verified:
            self.client.verify_model(self.model, self.model_id)
            self._verified = True
        options = {"temperature": TEMPERATURE, "seed": SEED}
        if self.num_ctx:
            options["num_ctx"] = self.num_ctx
        attempts = []
        for _ in range(2):
            resp = self.client.chat({"model": self.model, "stream": False, "think": self.think,
                                     "format": CLASSIFIER_SCHEMA, "options": options,
                                     "messages": [{"role": "user", "content": prompt}]})
            msg = resp.get("message", {})
            content = msg.get("content", "")
            ok = _parse(content) is not None
            attempts.append({"content": content, "thinking": msg.get("thinking"), "model": resp.get("model"),
                             "prompt_eval_count": resp.get("prompt_eval_count"), "eval_count": resp.get("eval_count"),
                             "total_duration_ns": resp.get("total_duration"), "done_reason": resp.get("done_reason"),
                             "parsed_ok": ok})
            if ok:
                break
        self.calls += 1
        return {"attempts": attempts}

    def score(self, text: str) -> Detection:
        rec = self.cache.get_or_call(self.key_material(text), lambda: self._call(fill(self.template, text=text)))
        parsed = _parse(rec["attempts"][-1]["content"])
        return Detection(score=float(parsed["p_phi"])) if parsed else Detection(score=1.0, ok=False)


class LivePresidio:
    """Presidio analyzer (as detector or verifier) and anonymizer (as de-identifier), pinned versions."""

    name = "presidio"

    def __init__(self, cache: JsonlCache):
        self.cache = cache
        self._an = self._anon = None

    def _engines(self):
        if self._an is None:
            for p, v in PRESIDIO_PINS.items():
                if metadata.version(p) != v:
                    raise RuntimeError(f"{p} {metadata.version(p)} installed, pinned {v}")
            from presidio_analyzer import AnalyzerEngine
            from presidio_analyzer.nlp_engine import NlpEngineProvider
            from presidio_anonymizer import AnonymizerEngine
            nlp = NlpEngineProvider(nlp_configuration={
                "nlp_engine_name": "spacy",
                "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}]}).create_engine()
            self._an = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
            self._anon = AnonymizerEngine()
        return self._an, self._anon

    @staticmethod
    def _key(kind: str, text: str) -> dict:
        return {"kind": kind, "versions": dict(PRESIDIO_PINS), "entities": PRESIDIO_ENTITIES, "text": text}

    def _analyze(self, text: str) -> list:
        an, _ = self._engines()
        return an.analyze(text=text, language="en", entities=PRESIDIO_ENTITIES)

    def score(self, text: str) -> Detection:
        def call():
            return {"results": [{"entity_type": r.entity_type, "start": r.start, "end": r.end,
                                 "score": float(r.score)} for r in self._analyze(text)]}
        rec = self.cache.get_or_call(self._key("presidio_analyze", text), call)
        return Detection(score=float(max((r["score"] for r in rec["results"]), default=0.0)))

    def deidentify(self, text: str) -> str:
        def call():
            from presidio_analyzer import RecognizerResult
            _, anon = self._engines()
            res = self._analyze(text)
            out = anon.anonymize(text=text, analyzer_results=[
                RecognizerResult(r.entity_type, r.start, r.end, r.score) for r in res])
            return {"output": out.text, "results": [{"entity_type": r.entity_type, "start": r.start,
                                                     "end": r.end, "score": float(r.score)} for r in res]}
        return self.cache.get_or_call(self._key("presidio_anonymize", text), call)["output"]
