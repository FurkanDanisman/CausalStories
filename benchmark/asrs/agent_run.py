"""Exploratory (Furkan, 2026-12-22): the airline-crew ASRS run regrouped by Claude agents, with implied and connect
done roughly by agents, to see what the method's output looks like under a much better grouping. Not the method.
Kept from the Gemma run (node level, independent of the grouping): the extracted nodes, their kinds, the chain-walk
arrows and every chain-walk question ("asked"), the did-it-happen answers.
From the agents (grid_asrs_crew/agents_work): event concepts + every event wording's concept (ev_assign_*.json),
participant concepts + assignments (participant_groups.json), and per report the implied values of the frequent
event concepts it does not name plus the arrows of the implied concepts (implied_connect_*.json).
Outcome: the concept E_NMAC takes NASA's classification in every report (1 near midair collision, 0 airborne conflict).
Two nodes of one report in one concept count once (happened if either did); arrows between them are dropped
(matrix.cells skips a concept paired with itself). The world graph stays acyclic by Step 7.

  python benchmark/asrs/agent_run.py prep      -> agents_work/ic_batch_*.json (inputs of the implied + connect agents)
  python benchmark/asrs/agent_run.py build     -> grid_asrs_crew/asrs_crew_ifr__agents/ (abstraction, implied, connect,
                                                  network.json via matrix.aggregate)"""
import glob, json, os, sys
from pathlib import Path
HERE = Path(__file__).parent; PIPE = HERE.parent.parent
sys.path.insert(0, str(PIPE))
SRC = PIPE / "grid_asrs_crew" / "asrs_crew_ifr__gemma__llm"
W = PIPE / "grid_asrs_crew" / "agents_work"
OUT = PIPE / "grid_asrs_crew" / "asrs_crew_ifr__agents"
MIN_NAMED = 0.05                     # implied is asked for event concepts named in >= 5% of reports (as IMPLIED_MIN_USAGE)
N_BATCH = int(os.environ.get("N_BATCH", 16))
# general concept -> its more specific forms (the agents coded "the specific form happened" for the general one as 1,
# null or 0 in different batches; a 0 there becomes unknown)
SPECIFIC = {"E010": ["E012", "E013", "E014", "E015", "E016", "E018"], "E025": ["E026", "E027"],
            "E017": ["E010", "E011", "E012", "E013", "E014", "E015", "E016", "E018"], "E192": ["E193"], "E050": ["E033", "E034", "E051"]}

graphs = [json.load(open(f)) for f in sorted(glob.glob(str(SRC / "*__gemma-kev.chain.json")))]
meta = {m["id"]: m for m in json.load(open(PIPE / "asrs_crew_ifr_v1_meta.json"))}
D = json.load(open(PIPE / "asrs_crew_ifr_v1.json"))
items = D if isinstance(D, list) else [{"id": k, "text": v} for k, v in D.items()]
TEXT = {(d.get("id") or d.get("name")): (d.get("text") or d.get("story")) for d in items}


def concepts():
    ev = {c["id"]: c for c in json.load(open(W / "event_concepts.json"))}
    pg = json.load(open(W / "participant_groups.json"))
    pa = {c["id"]: c for c in pg["concepts"]}
    assign = {("participant", w): c for w, c in pg["assign"].items()}
    for f in sorted(glob.glob(str(W / "ev_assign_*.json"))):
        assign.update({("event", w): c for w, c in json.load(open(f)).items()})
    name = {i: c["name"] for i, c in {**ev, **pa}.items()}
    return ev, pa, assign, name


def story_concepts(g, assign, name):
    """node -> concept name for one report; a node without a (known) concept becomes its own concept."""
    of = {}
    for v in g["nodes"]:
        k = g["kinds"].get(v, "event")
        cid = assign.get((k, v))
        if cid == "E_CONFLICT":                     # NASA's other label (= near collision 0): restates the outcome, left out
            continue
        of[v] = name[cid] if cid in name and not cid.endswith("_OTHER") else f"{v} [{k}]"
    return of


def happened(j, v):
    f = SRC / f"{j}__happened.json"
    h = json.load(open(f)) if f.exists() else {}
    ch = (h.get(v) or {}).get("choice")
    return {"happened": 1, "not happened": 0}.get(ch)


def prep():
    ev, pa, assign, name = concepts()
    n = len(graphs); named = {}
    for g in graphs:
        of = story_concepts(g, assign, name)
        for v, c in of.items():
            if g["kinds"].get(v, "event") == "event":
                named.setdefault(c, set()).add(g["id"])
    freq = [i for i, c in ev.items() if i not in ("E_NMAC", "E_CONFLICT") and len(named.get(c["name"], ())) / n >= MIN_NAMED]
    print(f"{len(freq)} event concepts named in >= {MIN_NAMED:.0%} of reports (asked in implied)")
    rows = []
    for g in graphs:
        of = story_concepts(g, assign, name)
        own = sorted(set(of.values()))
        missing = [i for i in freq if ev[i]["name"] not in own]
        rows.append({"id": g["id"], "text": TEXT[g["id"]], "own_concepts": own, "ask": missing})
    defs = {i: {"name": ev[i]["name"], "definition": ev[i]["definition"]} for i in freq}
    for b in range(N_BATCH):
        json.dump({"concepts": defs, "reports": rows[b::N_BATCH]}, open(W / f"ic_batch_{b:02d}.json", "w"), indent=1)
    print(f"wrote {N_BATCH} batches of ~{len(rows) // N_BATCH} reports")


def build():
    from pipeline import matrix
    ev, pa, assign, name = concepts()
    OUT.mkdir(exist_ok=True)
    ic = {}
    for f in sorted(glob.glob(str(W / "implied_connect_*.json"))):
        ic.update(json.load(open(f)))
    kind_of = {c["name"]: "event" for c in ev.values()} | {c["name"]: "participant" for c in pa.values()}
    conc, imp = {}, {}
    nmac = name["E_NMAC"]
    for g in graphs:
        j = g["id"]; of = story_concepts(g, assign, name)
        for v, c in of.items():
            conc.setdefault(c, {"kind": g["kinds"].get(v, "event"), "members": []})["members"].append([j, v, 1])
        vals = {}
        for v, c in of.items():
            if g["kinds"].get(v, "event") == "participant":
                vals[c] = 1
            else:
                h = happened(j, v)
                vals[c] = max(vals[c], h) if vals.get(c) is not None and h is not None else (h if h is not None else vals.get(c))
        for cid, x in ((ic.get(j) or {}).get("implied") or {}).items():
            if cid in ev and ev[cid]["name"] not in vals and x in (0, 1):
                vals[ev[cid]["name"]] = x
        for gen, spec in SPECIFIC.items():               # a general concept is not "did not happen" when its specific form did
            if gen in ev and vals.get(ev[gen]["name"]) == 0 and any(vals.get(ev[x]["name"]) == 1 for x in spec if x in ev):
                vals[ev[gen]["name"]] = None
        vals[nmac] = 1 if meta[j]["classification"] == "near midair collision" else 0
        imp[j] = {"values": vals}
        # chain files and happened files: links to the Gemma run (node level, unchanged)
        for suf in ("__gemma-kev.chain.json", "__happened.json"):
            dst = OUT / f"{j}{suf}"
            if not dst.exists() and (SRC / f"{j}{suf}").exists():
                os.symlink(SRC / f"{j}{suf}", dst)
    for c in kind_of:                                   # concepts no node joined (e.g. only implied): still listed
        conc.setdefault(c, {"kind": kind_of[c], "members": []})
    for g in graphs:                                    # participants a report does not name: 0 (as in the method)
        for c, d in conc.items():
            if d["kind"] == "participant":
                imp[g["id"]]["values"].setdefault(c, 0)
    # connect: an implied concept becomes a new node of the report; agent arrows -> answers, every other pair with the
    # report's concepts -> "none" (as the connect step asks them)
    for g in graphs:
        j = g["id"]; of = story_concepts(g, assign, name); d = ic.get(j) or {}
        new = {ev[cid]["name"]: {"group": ev[cid]["name"], "value": 1}
               for cid, x in (d.get("implied") or {}).items() if x == 1 and cid in ev and ev[cid]["name"] not in of.values()}
        stated = {}
        for h, rel, t in d.get("arrows") or []:
            h = ev[h]["name"] if h in ev else name.get(h, h); t = ev[t]["name"] if t in ev else name.get(t, t)
            if rel in ("enables", "blocks") and (h in new or t in new):
                stated[(h, t)] = rel
        rep = {}
        for v, c in of.items():
            rep.setdefault(c, v)                        # a node standing for each of the report's concepts
        edges, asked = [], []
        for n_ in new:
            for c, v in list(rep.items()) + [(m, m) for m in new if m != n_]:
                for h, t in ((n_, v), (v, n_)):
                    hc, tc = (n_ if h == n_ else c), (n_ if t == n_ else c)
                    rel = stated.get((hc, tc))
                    pr = {"enables": 0.0, "blocks": 0.0, "none": 1.0} if rel is None else {"enables": float(rel == "enables"), "blocks": float(rel == "blocks"), "none": 0.0}
                    asked.append({"head": h, "tail": t, "probs": pr})
                    if rel:
                        edges.append({"head": h, "tail": t, "rel": rel, "prob": 1.0})
        json.dump({"new_nodes": new, "edges": edges, "asked": asked, "chains": [], "log": []}, open(OUT / f"{j}__connect.json", "w"))
    json.dump({"concepts": conc, "grouping": {"form": "claude agents (exploratory)"}}, open(OUT / "abstraction.json", "w"), indent=1)
    json.dump(imp, open(OUT / "implied.json", "w"))
    res = matrix.aggregate(OUT, graphs)
    json.dump(res, open(OUT / "network.json", "w"), indent=1)
    u = res["usage"]
    print(f"built {OUT.name}: {len(conc)} concepts, {sum(1 for x in u.values() if x >= 0.05)} at usage >= 5%")


if __name__ == "__main__":
    {"prep": prep, "build": build}[sys.argv[1]]()
