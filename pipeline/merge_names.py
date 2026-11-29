"""Before Step 7: groups the naming step gave the same name (they differ only by a " (n)" suffix, which keeps names
unique) are one group when
  (1) they have exactly the same arrows (same neighbours, direction and sign), or
  (2) there is an arrow between them (an arrow from a thing to itself is not a causal arrow).
Merging renames the second group to the first everywhere (grouping, did-it-happen, implied, connect); a story with a
node in both counts once (happened if either did); the arrow between the two halves disappears. Steps 5-6 are then
computed again from the merged groups. Originals are kept as <file>.before_merge."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

SUFFIX = re.compile(r" \(\d+\)$")


def base(name: str) -> str:
    return SUFFIX.sub("", name)


def find_merges(concepts: dict, arrows: list[dict]) -> dict:
    """{group: group it merges into} by rules (1) and (2)."""
    kind = {c: d.get("kind", "event") for c, d in concepts.items()}
    sig = {c: frozenset([("in", base(a["head"]), a["rel"]) for a in arrows if a["tail"] == c] +
                        [("out", base(a["tail"]), a["rel"]) for a in arrows if a["head"] == c]) for c in concepts}
    linked = {(a["head"], a["tail"]) for a in arrows} | {(a["tail"], a["head"]) for a in arrows}
    ren = {}
    names = sorted(concepts, key=lambda c: (base(c), c != base(c), c))     # the unsuffixed name first
    for i, c in enumerate(names):
        if c in ren:
            continue
        for d in names[i + 1:]:
            if d in ren or base(d) != base(c) or kind[d] != kind[c]:
                continue
            if sig[d] == sig[c] or (c, d) in linked:
                ren[d] = c
    return ren


def _rename(x, ren):
    """Rename group names in keys and values; values of two keys that collide: the larger (happened if either)."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            k2 = ren.get(k, k) if isinstance(k, str) else k
            v2 = _rename(v, ren)
            if k2 in out and isinstance(v2, (int, float)) and isinstance(out[k2], (int, float)):
                out[k2] = max(out[k2], v2)
            elif k2 in out and v2 is None:
                pass
            elif k2 in out and out[k2] is None:
                out[k2] = v2
            elif k2 not in out:
                out[k2] = v2
        return out
    if isinstance(x, list):
        return [_rename(v, ren) for v in x]
    return ren.get(x, x) if isinstance(x, str) else x


def apply(outdir: Path, ren: dict) -> None:
    """Merge the groups in every file Steps 5-8 read."""
    outdir = Path(outdir)
    ab_p = outdir / "abstraction.json"
    ab = json.loads(ab_p.read_text())
    for d, c in ren.items():                                   # members of the second group join the first
        ab["concepts"][c]["members"] += ab["concepts"].pop(d)["members"]
    keep = {k: v for k, v in ab.items() if k not in ("decisions", "ties", "labels")}   # the grouping's own record stays
    ab.update(_rename(keep, ren))
    files = [ab_p, outdir / "implied.json"] + sorted(outdir.glob("*__happened.json")) + sorted(outdir.glob("*__connect.json"))
    for f in files:
        if f.exists() and not (f.parent / (f.name + ".before_merge")).exists():
            shutil.copy(f, f.parent / (f.name + ".before_merge"))
    ab_p.write_text(json.dumps(ab, indent=1))
    for f in files[1:]:
        if f.exists():
            f.write_text(json.dumps(_rename(json.loads(f.read_text()), ren), indent=1))
