"""Exploratory (Furkan, 2026-12-23): second Claude-agent ASRS run, with the general grouping prompt
(grid_asrs_crew/agents_v2_work/prompt_event_concepts.md: one test from Beckers and Halpern, no aviation terms, no
target number of concepts). Everything else as benchmark/asrs/agent_run.py, which this script reuses with its work
folder and output folder pointed at the new run. Not the method.
The general prompt forces no ids for NASA's two labels, so they are found here: the concept that the wording
"near midair collision" was assigned to is the outcome (its value is NASA's classification, as in agent_run), and the
concept of the wording "airborne conflict" is NASA's other label (left out, as in agent_run). A concept the agent
named "Other" counts as no concept.

  python benchmark/asrs/agent_run_v2.py prep    -> agents_v2_work/ic_batch_*.json
  python benchmark/asrs/agent_run_v2.py build   -> grid_asrs_crew/asrs_crew_ifr__agents_v2/"""
import sys
from pathlib import Path
HERE = Path(__file__).parent; PIPE = HERE.parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(PIPE))
import agent_run as ar                                                          # noqa: E402

ar.W = PIPE / "grid_asrs_crew" / "agents_v2_work"
ar.OUT = PIPE / "grid_asrs_crew" / "asrs_crew_ifr__agents_v2"
ar.SPECIFIC = {}                                                                # the first run's ids do not exist here
_concepts = ar.concepts


def concepts():
    ev, pa, assign, name = _concepts()
    nmac = assign.get(("event", "near midair collision")); conf = assign.get(("event", "airborne conflict"))
    assert nmac in ev and conf in ev and nmac != conf, (nmac, conf)
    other = {i for i, c in ev.items() if c["name"].strip().lower() == "other"}
    ren = {nmac: "E_NMAC", conf: "E_CONFLICT", **{i: "E_OTHER" for i in other}}
    ev = {ren.get(i, i): {**c, "id": ren.get(i, i)} for i, c in ev.items() if i not in other}
    assign = {k: ren.get(v, v) for k, v in assign.items()}
    for c in ev.values():                              # names changed by hand (Furkan, 2026-12-24)
        c["name"] = RENAME.get(c["name"], c["name"])
    name = {i: c["name"] for i, c in {**ev, **pa}.items()}
    return ev, pa, assign, name


# The agent named this concept "Conflict ending"; its wordings are the collision-avoidance system's "clear of conflict"
# message ("clearing the conflict", "receiving clear of conflict", "RA ending"), which follows every avoidance command,
# near collision or not. The old name read as the outcome of the story.
RENAME = {}        # was {"Conflict ending": "Collision-avoidance system clear-of-conflict message"}; the agent's name is back
ar.concepts = concepts
# TWO_OUTCOMES (Furkan, 2026-12-24): NASA's two labels as two nodes, each with its own arrows from the reports, in
# place of one node (near collision 1 / airborne conflict 0) with the second label's node left out. An event that
# works against both can then be drawn. Values: each node is 1 in the reports with its label and 0 in the others.
TWO_OUTCOMES = False
# Third box (Furkan, 2026-12-24): "Airborne conflict" is the situation at the start (value from the text); the two
# endings are NASA's label: Near midair collision (1 = dangerously close) and LESS (1 = not dangerously close).
LESS = "Less severe conflict"
# PLAIN_OUTCOMES (agent_run_v3.py): NASA's two labels are concepts like any other: value from the report's text
# (did-it-happen) or from the implied step, no value taken from NASA's label, both shown to the implied + connect agents.
PLAIN_OUTCOMES = False
ARROW_WEIGHTS_FROM_AGENTS = False   # LABELS=2: values from the label, arrows weighted as in the build without labels
LABEL_VALUES = False       # agent_run_v3.py with LABELS=1: the values of the two outcome boxes come from NASA's label
LESS_BOX = False            # the hand-made third box and its moved arrows: off
_story_concepts = ar.story_concepts


def story_concepts(g, assign, name):
    of = _story_concepts(g, assign, name)
    if TWO_OUTCOMES:
        for v in g["nodes"]:
            if assign.get((g["kinds"].get(v, "event"), v)) == "E_CONFLICT":
                of[v] = name["E_CONFLICT"]
    return of


ar.story_concepts = story_concepts
# a pair the agent did not write down (ic_prompt.md: written down only if its probability of "none" is below 0.95)
SILENT = {"enables": 0.0, "blocks": 0.0, "none": 1.0}


def build():
    """As agent_run.build, with the agents' probabilities (ic_prompt.md of this run: the method's implied and arrow
    questions, answered with a probability for every option). Implied: the most probable of happened / not happened /
    cannot tell is the answer, as with Kev's choice. Arrows: the agent's probabilities of enables / blocks / none go
    into the connect file as they are; a pair the agent did not write down is "none" with probability 1 (the prompt
    tells the agent so)."""
    import glob, json, os
    from pipeline import matrix
    ev, pa, assign, name = concepts(); OUT, W, SRC = ar.OUT, ar.W, ar.SRC
    OUT.mkdir(exist_ok=True)
    ic = {}
    for f in sorted(glob.glob(str(W / "implied_connect_*.json"))):
        ic.update(json.load(open(f)))
    kind_of = {c["name"]: "event" for c in ev.values()} | {c["name"]: "participant" for c in pa.values()}
    conc, imp = {}, {}; nmac = name["E_NMAC"]

    def choice(tr):                                   # [p_happened, p_not_happened, p_cannot_tell] -> 1 / 0 / None
        if not (isinstance(tr, list) and len(tr) == 3):
            return None
        return [1, 0, None][max(range(3), key=lambda i: tr[i])]

    for g in ar.graphs:
        j = g["id"]; of = ar.story_concepts(g, assign, name)
        for v, c in of.items():
            conc.setdefault(c, {"kind": g["kinds"].get(v, "event"), "members": []})["members"].append([j, v, 1])
        vals = {}
        for v, c in of.items():
            if g["kinds"].get(v, "event") == "participant":
                vals[c] = 1
            else:
                h = ar.happened(j, v)
                vals[c] = max(vals[c], h) if vals.get(c) is not None and h is not None else (h if h is not None else vals.get(c))
        probs = {}
        for cid, tr in ((ic.get(j) or {}).get("implied") or {}).items():
            if cid in ev and ev[cid]["name"] not in vals:
                x = choice(tr)
                probs[ev[cid]["name"]] = tr
                if x in (0, 1):
                    vals[ev[cid]["name"]] = x
        if not PLAIN_OUTCOMES:
            vals[nmac] = 1 if ar.meta[j]["classification"] == "near midair collision" else 0
        if LABEL_VALUES:                 # two separate boxes, both filled from NASA's label (exactly one of them is 1)
            vals[nmac] = 1 if ar.meta[j]["classification"] == "near midair collision" else 0
            vals[name["E_CONFLICT"]] = 1 - vals[nmac]
            aw = {c: probs.pop(c) for c in (nmac, name["E_CONFLICT"]) if c in probs}   # a label is not an implied answer: weight 1
        if TWO_OUTCOMES and LESS_BOX:    # airborne conflict keeps its value from the text (the situation at the start)
            vals[LESS] = 1 - vals[nmac]
        imp[j] = {"values": vals, "implied_probabilities": probs}
        if LABEL_VALUES and ARROW_WEIGHTS_FROM_AGENTS and aw:        # arrows only: the agent's implied probability still
            imp[j]["arrow_only_probabilities"] = aw                  # weights this report's answers at the combine step
        for suf in ("__gemma-kev.chain.json", "__happened.json"):
            dst = OUT / f"{j}{suf}"
            if not dst.exists() and not dst.is_symlink() and (SRC / f"{j}{suf}").exists():
                os.symlink(SRC / f"{j}{suf}", dst)
    for c in kind_of:
        conc.setdefault(c, {"kind": kind_of[c], "members": []})
    if TWO_OUTCOMES and LESS_BOX:
        conc.setdefault(LESS, {"kind": "event", "members": []})
    for g in ar.graphs:
        for c, d in conc.items():
            if d["kind"] == "participant":
                imp[g["id"]]["values"].setdefault(c, 0)
    for g in ar.graphs:
        j = g["id"]; of = ar.story_concepts(g, assign, name); d = ic.get(j) or {}
        # as the method's connect step (run.py): an implied event with value 1 OR 0 becomes a new node; only "cannot tell" does not
        new = {ev[cid]["name"]: {"group": ev[cid]["name"], "value": choice(tr)}
               for cid, tr in (d.get("implied") or {}).items() if choice(tr) in (0, 1) and cid in ev and ev[cid]["name"] not in of.values()}
        stated = {}
        for a in d.get("arrows") or []:
            if not (isinstance(a, list) and len(a) == 5):
                continue
            h, t, pe, pb, pn = a
            h = ev[h]["name"] if h in ev else name.get(h, h); t = ev[t]["name"] if t in ev else name.get(t, t)
            h, t = RENAME.get(h, h), RENAME.get(t, t)             # the agents wrote own concepts by their old names
            tot = (pe + pb + pn) or 1.0
            if h in new or t in new:
                stated[(h, t)] = {"enables": pe / tot, "blocks": pb / tot, "none": pn / tot}
        rep = {}
        for v, c in of.items():
            rep.setdefault(c, v)
        edges, asked = [], []
        for n_ in new:
            for c, v in list(rep.items()) + [(m, m) for m in new if m != n_]:
                if TWO_OUTCOMES and not PLAIN_OUTCOMES and c == name["E_CONFLICT"]:
                    continue            # the agents were not shown this node: the pair was not asked, it is not a silent pair
                for h, t in ((n_, v), (v, n_)):
                    hc, tc = (n_ if h == n_ else c), (n_ if t == n_ else c)
                    pr = stated.get((hc, tc)) or dict(SILENT)
                    asked.append({"head": h, "tail": t, "probs": pr})
                    rel = max(pr, key=pr.get)
                    if rel != "none":
                        edges.append({"head": h, "tail": t, "rel": rel, "prob": pr[rel]})
        json.dump({"new_nodes": new, "edges": edges, "asked": asked, "chains": [], "log": []}, open(OUT / f"{j}__connect.json", "w"))
    json.dump({"concepts": conc, "grouping": {"form": "claude agents, general grouping prompt (exploratory)"}}, open(OUT / "abstraction.json", "w"), indent=1)
    json.dump(imp, open(OUT / "implied.json", "w"))
    real = matrix.prune_shortcuts                      # the no-cut shortcut check is very slow at thousands of groups and
    matrix.prune_shortcuts = lambda arrows_, table, alpha=None: (arrows_, [{"note": "no-cut shortcut check skipped; it is run at each usage cut when the world graph is built"}])
    try:                                               # is not used by the graphs at a cut (they run it again)
        res = matrix.aggregate(OUT, ar.graphs)
    finally:
        matrix.prune_shortcuts = real
    json.dump(res, open(OUT / "network.json", "w"), indent=1)
    u = res["usage"]
    print(f"built {OUT.name}: {len(conc)} concepts, {sum(1 for x in u.values() if x >= 0.05)} at usage >= 5%, {sum(1 for x in u.values() if x >= 0.10)} at >= 10%")


if __name__ == "__main__":
    {"prep": ar.prep, "build": build}[sys.argv[1]]()
