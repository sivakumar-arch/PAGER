"""Structure-only probe of the PhysioNet "Deidentified Medical Text" files (run before the protocol is frozen).

Prints counts and tag category labels only. It never prints note text, PHI values or
surrogate values, so its output may be shared. Run on the machine that holds the data:

    python experiments/chain/probe_physionet_format.py ~/physionet/physionet.org/files/deidentifiedmedicaltext/1.0

What it checks:
  1. how records are delimited in id.text and id.res (START_OF_RECORD / END_OF_RECORD markers);
  2. how PHI tags look in id.res (count of [** ... **] tags; category labels with digits removed);
  3. whether each id.res record aligns with its id.text record when every tag is treated as a gap
     (this is how gold PHI values will be recovered: the id.text span that each tag replaces).
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

REC = re.compile(r"START_OF_RECORD=([^|\n]*)\|\|\|\|([^|\n]*)\|\|\|\|(.*?)\|\|\|\|END_OF_RECORD", re.S)
TAG = re.compile(r"\[\*\*(.*?)\*\*\]", re.S)


def label(tag_body: str) -> str:
    s = re.sub(r"\d+", "", tag_body)          # drop record-specific numbers
    s = re.sub(r"\s+", " ", s).strip()
    return s[:40] if s else "<empty>"


def main(folder: str) -> None:
    d = Path(folder).expanduser()
    text, res = (d / "id.text").read_text(errors="replace"), (d / "id.res").read_text(errors="replace")
    print(f"id.text: {len(text):,} chars; id.res: {len(res):,} chars")
    for name, s in (("id.text", text), ("id.res", res)):
        print(f"{name}: START_OF_RECORD x{s.count('START_OF_RECORD')}, END_OF_RECORD x{s.count('END_OF_RECORD')}")
    rt, rr = REC.findall(text), REC.findall(res)
    print(f"records parsed: id.text {len(rt)}, id.res {len(rr)}")
    if not rt or not rr:
        print("Record pattern not found: send this output; the loader must be adapted before the protocol is frozen.")
        return
    keys_t, keys_r = [(a, b) for a, b, _ in rt], [(a, b) for a, b, _ in rr]
    print(f"same record keys in same order: {keys_t == keys_r}; distinct patients: {len({a for a, _ in keys_t})}")
    print(f"[** **] tags in id.text: {len(TAG.findall(text))}; in id.res: {len(TAG.findall(res))}")
    cats = Counter(label(t) for t in TAG.findall(res))
    print(f"distinct tag labels (digits removed): {len(cats)}; top 40 by count:")
    for lab, n in cats.most_common(40):
        print(f"  {n:6d}  {lab}")

    aligned, failed, gaps = 0, 0, 0
    lens = Counter()
    for (_, _, body_t), (_, _, body_r) in zip(rt, rr):
        parts = TAG.split(body_r)              # literal, tag, literal, tag, ...
        literals = parts[0::2]
        pattern = "(.+?)".join(re.escape(x) for x in literals)
        m = re.fullmatch(pattern, body_t, re.S)
        if m:
            aligned += 1
            gaps += len(m.groups())
            for g in m.groups():
                lens["1" if len(g) <= 1 else "2-3" if len(g) <= 3 else "4-10" if len(g) <= 10 else ">10"] += 1
        else:
            failed += 1
    print(f"alignment id.res -> id.text: {aligned} records aligned, {failed} not aligned; PHI spans recovered: {gaps}")
    print(f"recovered span lengths (characters): {dict(lens)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "~/physionet/physionet.org/files/deidentifiedmedicaltext/1.0")
