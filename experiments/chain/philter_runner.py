"""Philter worker for the external checks (Amendment 1, E1). Runs in the separate Python 3.11 environment.

    ~/philter-venv311/bin/python experiments/chain/philter_runner.py --in IN.jsonl --out OUT.jsonl

Reads {"key", "text"} lines and writes {"key", "output", "n_masked"} lines: the asterisk-masked
text (Philter's default "philter_delta" configuration) and the number of characters Philter masked
(positions that became "*" and were not "*" before). The same call serves as de-identifier (output)
and as verifier (n_masked > 0 means Philter found PHI). It never prints
text; it prints one JSON line of versions at the end. Must not import project code (different Python).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from importlib import metadata
from pathlib import Path

import philter_lite


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = Path(philter_lite.__file__).parent / "configs" / "philter_delta.toml"
    filters = philter_lite.load_filters(str(cfg))
    done = set()
    out_path = Path(args.out)
    if out_path.exists():                       # resumable
        done = {json.loads(x)["key"] for x in out_path.read_text(encoding="utf-8").splitlines() if x.strip()}
    n = 0
    with out_path.open("a", encoding="utf-8") as out:
        for line in Path(args.inp).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["key"] in done:
                continue
            include_map, _exclude, _tracker = philter_lite.detect_phi(rec["text"], patterns=filters)
            masked = philter_lite.transform_text_asterisk(rec["text"], include_map)
            n_masked = sum(1 for a, b in zip(rec["text"], masked) if b == "*" and a != "*")
            out.write(json.dumps({"key": rec["key"], "output": masked, "n_masked": n_masked},
                                 ensure_ascii=False) + "\n")
            n += 1
    print(json.dumps({"processed": n, "philter-lite": metadata.version("philter-lite"),
                      "nltk": metadata.version("nltk"), "python": sys.version.split()[0],
                      "config": cfg.name, "config_sha256": hashlib.sha256(cfg.read_bytes()).hexdigest(),
                      "filters": len(filters)}))


if __name__ == "__main__":
    main()
