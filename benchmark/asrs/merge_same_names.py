"""Merges the groups of a run whose names differ only by a ' (n)' suffix (e.g. 'AIR TRAFFIC CONTROL (2)' into 'AIR
TRAFFIC CONTROL'), unconditionally (Furkan, 2026-12-22), exactly as the same-name rule merges (pipeline/merge_names.apply:
a story with a node in both counts once, happened if either did); then Steps 5-6 are computed again and network.json
is rewritten. Originals stay as <file>.before_merge and network.json.before_manual (as benchmark/gd3_manual_merges.py).
Usage: python benchmark/asrs/merge_same_names.py <run dir> ["<merged group>=<group it joins>" ...]"""
import glob, json, re, shutil, sys
from pathlib import Path
PIPE = Path(__file__).resolve().parent.parent.parent; sys.path.insert(0, str(PIPE))
from pipeline import matrix, merge_names
R = Path(sys.argv[1]).resolve()
concepts = json.loads((R / "abstraction.json").read_text())["concepts"]
base = lambda n: re.sub(r" \(\d+\)$", "", n)
ren = {c: base(c) for c in concepts if base(c) != c and base(c) in concepts and concepts[base(c)]["kind"] == concepts[c]["kind"]}
for x in sys.argv[2:]:                          # extra merges asked for by name: "<merged group>=<group it joins>"
    d, c = x.split("=", 1)
    if d in concepts and c in concepts: ren[d] = c
if not ren:
    print("nothing to merge"); sys.exit()
if not (R / "network.json.before_manual").exists():
    shutil.copy(R / "network.json", R / "network.json.before_manual")
merge_names.apply(R, ren)
graphs = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(R / "*__gemma-kev.chain.json")))]
(R / "network.json").write_text(json.dumps(matrix.aggregate(R, graphs), indent=2))
print(f"merged {len(ren)} groups:", ", ".join(f"{d} -> {c}" for d, c in sorted(ren.items())))
