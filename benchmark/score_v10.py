"""Scores of a direct_run.py run and its competing methods on the new stories (draft_worlds_v10), with the unchanged
scorer (evaluate_run.py). True worlds: worlds_v10.py. Causal Stories is scored with the combine functions it was built
with (implied answers weighted, shortcut check with all stories), at every usage cut; the others as they output them.

  JUDGE_URL=... JUDGE=... JUDGE_SLUG=... python benchmark/score_v10.py RUNS_FOLDER ...  -> RUNS_FOLDER/scores.txt"""
import contextlib, io, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
os.environ.update(STORIES="draft_worlds_v10", FLIP_OPPOSITE="1", SHORTCUT="weighted")
for k in ("LABELS", "WRITTEN13", "NOSHORTCUT", "JUDGE_ONLY"):
    os.environ.pop(k, None)
sys.path[:0] = [str(HERE), str(HERE / "draft_worlds_v10"), str(HERE / "asrs"), str(HERE.parent)]
import worlds_v10                                              # noqa: E402,F401  (patches worlds_random in memory)
import evaluate_run as ev                                      # noqa: E402
import agent_run_v3 as r3                                      # noqa: E402  (patches pipeline.matrix)
CUTS = [0, 5, 10, 15, 20, 25, 30]; MAIN = 10


def score(world, folder, cut):
    r3.ar.OUT = Path(folder); r3.wv._W.clear(); r3.wv._WA.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        ev.main(world, folder, cut / 100)
    f = [Path(folder) / f"evaluation_{ev.SLUG}{x}_cut{cut:02d}.json" for x in ("_flip", "")]
    return json.load(open(max((p for p in f if p.exists()), key=lambda p: p.stat().st_mtime)))


def tables(root):
    out = []
    say = lambda s: (print(s, flush=True), out.append(s))
    for w in ("mental_health", "addiction", "eyewitness"):
        R = root / w
        if not R.exists():
            continue
        if (R / "C5").exists() and not (R / "C5agg" / "network.json").exists():
            subprocess.run([sys.executable, str(HERE / "alt_aggregate.py"), "C5agg", str(R / "C5"), str(R / "C5agg")], stdout=subprocess.DEVNULL)
        say(f"\n{root.name}, {w} (judge {ev.SLUG})\n{'':24}  single stories              world graph\n{'':24}  nodes arrows score   nodes arrows  SID  score")
        for label, ind, agg in (("Causal Stories", "ours/graph", "ours/graph"), ("Per-story prompting", "C1", None),
                                ("Causal Map", "C5", "C5agg"), ("Whole-corpus prompting", None, "C6")):
            a = b = "    -      -     - "; note = ""
            try:
                cut = MAIN if label == "Causal Stories" else 0
                if ind:
                    s = score(w, R / ind, cut)["individual_summary"]["all"]
                    a = f" {s['node_F1']:.2f}   {s['arrows']:.2f}   {s['score']:.2f}"
                    bad = sum(1 for f in (R / ind).glob("*.chain.json") if json.load(open(f)).get("failed"))
                    note = f"  ({bad} stories failed)" if bad else ""
                if agg:
                    g = score(w, R / agg, cut)["aggregated"]
                    b = f" {g['node_F1']:.2f}   {g['arrows']:.2f}  {g['sid']:.2f}  {g['score']:.2f}"
            except Exception as e:
                note = f"  NOT SCORED: {type(e).__name__}: {str(e)[:120]}"
            say(f"{label:24} {a}   {b}{note}")
        try:
            say("Causal Stories, world score at usage cut " + "  ".join(f"{c}%: {score(w, R / 'ours/graph', c)['aggregated']['score']:.2f}" for c in CUTS))
        except Exception as e:
            say(f"usage cuts NOT SCORED: {type(e).__name__}: {str(e)[:120]}")
    (root / "scores.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    for r in map(Path, sys.argv[1:]):
        if r.exists():
            tables(r)
