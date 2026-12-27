"""Exploratory (Furkan, 2026-12-24): third Claude-agent ASRS run. As agent_run_v2_weighted.py (general grouping
prompt, the method's implied and arrow questions with probabilities, implied events weighted by their probability,
a pair the agent did not write down = none 0.95), with ONE change: NASA's two labels, "Near midair collision" and
"Airborne conflict", are two concepts like any other. Nothing is merged, nothing is left out, no value is taken from
NASA's label, and the implied + connect agents are shown both. No hand edits (no renames, no extra boxes).
The grouping (event concepts, wording assignments, participant groups) is the second run's, linked into the work folder.

  python benchmark/asrs/agent_run_v3.py prep                  -> agents_v3_work/ic_batch_*.json
  python benchmark/asrs/agent_run_v3.py build                 -> grid_asrs_crew/asrs_crew_ifr__agents_v3/
  python benchmark/asrs/agent_run_v3.py plot 0.05 <plot script>"""
import json, sys, runpy
from pathlib import Path
HERE = Path(__file__).parent; PIPE = HERE.parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(PIPE))
import agent_run_v2_weighted as wv                                              # noqa: E402
v2, ar = wv.v2, wv.ar
ar.W = PIPE / "grid_asrs_crew" / "agents_v3_work"
ar.OUT = PIPE / "grid_asrs_crew" / "asrs_crew_ifr__agents_v3"
v2.TWO_OUTCOMES, v2.PLAIN_OUTCOMES, v2.LESS_BOX, v2.RENAME = True, True, False, {}
import os                                                                       # noqa: E402
if os.environ.get("LABELS") == "2":      # as LABELS=1 for the values; the ARROWS are decided as in the build without
    v2.LABEL_VALUES = v2.ARROW_WEIGHTS_FROM_AGENTS = True      # labels (same answers, same weights). Own output folder.
    ar.OUT = PIPE / "grid_asrs_crew" / "asrs_crew_ifr__agents_v3_story"
if os.environ.get("LABELS") == "1":      # same run, same agent answers and arrows; only the VALUES of the two outcome
    v2.LABEL_VALUES = True               # boxes are NASA's label (Furkan, 2026-12-24). Own output folder.
    ar.OUT = PIPE / "grid_asrs_crew" / "asrs_crew_ifr__agents_v3_labels"


def prep():
    ev, pa, assign, name = ar.concepts()
    n = len(ar.graphs); named = {}
    for g in ar.graphs:
        for v, c in ar.story_concepts(g, assign, name).items():
            if g["kinds"].get(v, "event") == "event":
                named.setdefault(c, set()).add(g["id"])
    freq = [i for i, c in ev.items() if len(named.get(c["name"], ())) / n >= ar.MIN_NAMED]      # the two labels included
    print(f"{len(freq)} event concepts named in >= {ar.MIN_NAMED:.0%} of reports (asked in implied)")
    rows = []
    for g in ar.graphs:
        own = sorted(set(ar.story_concepts(g, assign, name).values()))
        rows.append({"id": g["id"], "text": ar.TEXT[g["id"]], "own_concepts": own, "ask": [i for i in freq if ev[i]["name"] not in own]})
    defs = {i: {"name": ev[i]["name"], "definition": ev[i]["definition"]} for i in freq}
    for b in range(ar.N_BATCH):
        json.dump({"concepts": defs, "reports": rows[b::ar.N_BATCH]}, open(ar.W / f"ic_batch_{b:02d}.json", "w"), indent=1)
    print(f"wrote {ar.N_BATCH} batches of ~{len(rows) // ar.N_BATCH} reports; asked values in all: {sum(len(r['ask']) for r in rows)}")


if os.environ.get("WRITTEN13") == "1":   # TEST (Furkan, 2026-12-24), with LABELS=2: for thirteen named pairs the combine step
    ar.OUT = PIPE / "grid_asrs_crew" / "asrs_crew_ifr__agents_v3_story_written13"      # uses the written answers only
    _C, _N = "Collision-avoidance system avoidance command, direction not stated", "Near midair collision"
    _F, _K = "Crew following the avoidance command", "Aircraft converging or on a collision course"
    WRITTEN_ONLY = {("Controller pointing out traffic", "Seeing the other aircraft"), (_K, "Controller pointing out traffic"),
                    (_F, "Telling the controller about the avoidance command or maneuver"), (_F, _N), (_F, "Climbing"),
                    ("Seeing the other aircraft", "Taking evasive action"), ("Taking evasive action", _N),
                    ("OTHER AIRCRAFT OF UNSTATED TYPE AND ITS PILOT", _N), (_K, "Taking evasive action"), (_C, _N),
                    ("Collision-avoidance system command to climb", "Climbing"), (_C, "Disconnecting the autopilot"),
                    ("Going around", "Flying the approach")}
    _cells13 = wv.matrix.cells

    def cells13(outdir, abst, graphs, ids=False):
        out = _cells13(outdir, abst, graphs, ids=ids)
        silent = lambda pr: abs(pr["none"] - v2.SILENT["none"]) < 1e-9 and abs(pr["enables"] - v2.SILENT["enables"]) < 1e-9
        for c in out.values():
            for key in WRITTEN_ONLY:
                if key in c:
                    c[key] = [x for x in c[key] if not silent(x[1] if ids else x)]
        return out
    wv.matrix.cells = wv.cells = cells13
if os.environ.get("NOSHORTCUT") == "1":  # Furkan, 2026-12-24: the shortcut check of Step 7 is switched off for this graph
    wv.matrix.prune_shortcuts = lambda arrows_, table, alpha=None: (arrows_, [])


def prune_shortcuts_weighted(arrows_, table, alpha=None):
    """TEST (Furkan, 2026-12-26): the shortcut check with every report behind the arrow, weighted by group size.
    Candidates as in matrix.prune_shortcuts (A -> C where C has another parent B that A reaches). The reports where A and
    C are known are split by the middle events B: happened / did not happen / not mentioned. Within each group the
    reports with A = 1 are compared with those with A = 0, and the groups are combined in ONE exact stratified test
    (the exact form of the Cochran-Mantel-Haenszel test: the number of reports with A = 1 and C = 1, summed over the
    groups, against its distribution when A makes no difference in any group; a group counts by its reports).
    The arrow stays if the test shows a difference (p < alpha), and also if the reports cannot test it: with these
    group sizes no outcome of the test could reach alpha (few or no reports with A = 0, or C nearly constant)."""
    import numpy as np
    from scipy.stats import hypergeom
    alpha = wv.matrix.ALPHA if alpha is None else alpha
    E = {(a["head"], a["tail"]) for a in arrows_}
    out = {}
    for x, y in E:
        out.setdefault(x, set()).add(y)

    def reach(u):
        seen, st = set(), [u]
        while st:
            for w_ in out.get(st.pop(), ()):
                if w_ not in seen:
                    seen.add(w_); st.append(w_)
        return seen
    rows, drop, report = list(table.values()), set(), []
    for A, C in sorted(E):
        ra = reach(A)
        meds = sorted(B for B, c in E if c == C and B != A and B in ra)
        if not meds:
            continue
        known = [r for r in rows if r.get(A) in (0, 1) and r.get(C) in (0, 1)]
        groups = {}
        for r in known:
            groups.setdefault(tuple(r.get(B) for B in meds), []).append(r)
        pmf, obs, parts = np.array([1.0]), 0, []
        for key, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
            n1 = sum(r[A] == 1 for r in rs); n0 = len(rs) - n1; K = sum(r[C] == 1 for r in rs)
            a = sum(r[A] == 1 and r[C] == 1 for r in rs)
            parts.append({"middle": dict(zip(meds, key)), "c_given_a1": [a, n1], "c_given_a0": [K - a, n0]})
            lo, hi = max(0, K - n0), min(n1, K)
            pmf = np.convolve(pmf, hypergeom.pmf(np.arange(lo, hi + 1), n1 + n0, K, n1)); obs += a - lo
        p = float(pmf[pmf <= pmf[obs] * (1 + 1e-9)].sum()); pmin = float(pmf.min())
        keep = p < alpha or pmin >= alpha
        if not keep:
            drop.add((A, C))
        report.append({"arrow": [A, C], "through": meds, "groups": parts, "p": p, "smallest_possible_p": pmin, "kept": keep,
                       "reason": "direct effect" if p < alpha else ("the reports cannot test it (kept)" if keep else "no direct effect")})
    return [a for a in arrows_ if (a["head"], a["tail"]) not in drop], report


if os.environ.get("SHORTCUT") == "weighted":
    wv.matrix.prune_shortcuts = prune_shortcuts_weighted


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep()
    elif sys.argv[1] == "build":
        v2.build()
    else:
        cut, script = sys.argv[2], sys.argv[3]
        sys.argv = [script, f"--cut={cut}"]
        runpy.run_path(script, run_name="__main__")
