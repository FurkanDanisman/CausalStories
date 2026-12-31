"""The method of the Claude run (benchmark/asrs/agent_run_v3.py) for an open model, by direct prompting: the same steps
and the same questions, but the stories and lists are pasted into the prompt and the model answers there (Furkan,
2026-12-28). It works on any collection of texts. The prompts, checks and combine code are the ones of
asrs/gemma_v3_run.py and asrs/agent_run_v3.py; nothing is copied. Only words about the collection change (WORDS).
No outcome labels and no hand-picked arrow rule: those belong to the NASA reports only.
One rule is added to the grouping (Furkan, 2026-12-28; not in the Claude run): "X" and "not X" are one concept. A phrase
that says X did not happen ("failing to X") is assigned to X as "not <id>": its value is turned round and its arrows
swap enables and blocks, with the opposite members (sign -1) that pipeline/matrix.py already has.
A concept must be named after one event, never after a topic with several outcomes (Furkan, 2026-12-31).

  python benchmark/direct_run.py COLLECTION TEXTS.json RUN_FOLDER STEP
STEP: show     write the prompts to RUN_FOLDER/work/prompts_shown.txt, no model call (needs step 1's graphs)
      story    step 1: one graph per text (run.py: chain-nodes, chain-kev, node-happened), all by the same model
      group    step 2: concept lists, every phrase assigned
      implied  step 3: implied concepts and their arrows, with probabilities
      build    step 4: combine (no model)
Environment: GEMMA_URL (server, default http://localhost:8000/v1), GEMMA_MODEL (default: the server's first model),
GRAPHS (folder with step 1's graphs, default RUN_FOLDER/story_graphs), WORKERS, REPORTS_PER_CALL."""
import collections, glob, json, os, re, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; PIPE = HERE.parent
sys.path.insert(0, str(PIPE)); sys.path.insert(0, str(HERE / "asrs"))
import gemma_v3_run as gr                                                       # noqa: E402

NASA = "safety reports written by airline pilots about a near collision or a conflict with another aircraft"
NASA_EXAMPLE = '"we never got a traffic call from the controller" makes "controller pointing out traffic" a node'
WORDS = {"stories": {NASA: "personal stories told by the people who lived them",
                     NASA_EXAMPLE: '"the insurer never called me back" makes "insurer calling back" a node'},
         "asrs": {}}
# the added rule: (text of the prompt it follows or precedes, the prompt with the rule)
_A = "  numbers do not matter: they do not change what the event causes.\n"
_B = 'If no concept fits, use "E_OTHER"'
RULES = {_A: _A + '''- A phrase that says that an event did not happen (not X, failing to X, no X)
  belongs to the same concept as X: it is the same event, answered with no. Name
  the concept by the event happening. This holds only for plain negation: an
  event that prevents, stops or corrects X is a different event.
- The name of a concept must be one event that either happened or did not happen
  in a text, for example "the car breaking down". It must not be a topic that
  covers different outcomes, for example "the state of the car".
''', _B: '''If the phrase says that the event of the concept did not happen (not X, failing to X, no X), write "not " before the id, for example "not E003"; only for plain negation: an event that prevents, stops or corrects X is a different event. ''' + _B}
SIGN = {}                                         # event phrase -> -1 if it states its concept as not happened
PER_FILE = 850                                    # phrases per assignment call (about the size used for the NASA reports)
collection, texts, run, step = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), sys.argv[4]
GRAPHS = Path(os.environ.get("GRAPHS", run / "story_graphs")).resolve()
W = run / "work"
T = {d["id"]: d["text"] for d in json.load(open(texts))}
PROMPTS = {"prompt_event_concepts.md": gr.IN2 / "prompt_event_concepts.md", "ic_prompt.md": gr.IN3 / "ic_prompt.md"}
_call = gr.call


def reword(p):
    p = p.replace("1,628 texts", f"{len(T):,} texts")
    for a, b in WORDS[collection].items():
        p = p.replace(a, b)
    for a, b in RULES.items():
        p = p.replace(a, b)
    return p


def take(d, todo, valid, other, got):
    """gemma_v3_run._take, with "not <id>" as a valid answer for an event phrase."""
    for k, v in ((d.get("assign") if isinstance(d, dict) else None) or {}).items():
        v = v.strip() if isinstance(v, str) else None
        ok = v in valid or v == other or (v and other == "E_OTHER" and v.startswith("not ") and v[4:].strip() in valid)
        if str(k).strip().isdigit() and int(k) in todo and ok:
            got[int(k)] = "not " + v[4:].strip() if v.startswith("not ") else v
    return [i for i in todo if i not in got]


def setup():
    """Work folder: the two prompt files as they are, and the phrase lists of step 1."""
    W.mkdir(parents=True, exist_ok=True)
    for f, src in PROMPTS.items():
        (W / f).write_text(src.read_text())
    G = [json.load(open(f)) for f in sorted(glob.glob(str(GRAPHS / "*.chain.json")))]
    assert G, f"no graphs of step 1 in {GRAPHS}"
    assert {g["id"] for g in G} <= set(T), "graphs of other texts"
    if len(G) < len(T):
        print(f"WARNING: {len(T) - len(G)} texts have no graph from step 1")
    n = {"event": collections.Counter(), "participant": collections.Counter()}
    for g in G:
        for v in g["nodes"]:
            n[g["kinds"].get(v, "event")][v] += 1
    rows = {k: [f"{c}\t{w}\n" for w, c in sorted(x.items(), key=lambda t: (-t[1], t[0]))] for k, x in n.items()}
    (W / "event_wordings.tsv").write_text("".join(rows["event"]))
    (W / "participant_wordings.tsv").write_text("".join(rows["participant"]))
    for i in range(0, len(rows["event"]), PER_FILE):
        (W / f"ev_batch_{i // PER_FILE}.tsv").write_text("".join(rows["event"][i:i + PER_FILE]))
    gr.IN2 = gr.IN3 = gr.W = W; gr.RAW = W / "raw"
    assert (W / "prompt_event_concepts.md").read_text().count(_A) == 1 and gr.ASSIGN.count(_B) == 1, "prompt changed"
    gr._take = take
    gr.call = lambda tag, prompt: _call(tag, reword(prompt))
    return G


def method(G):
    """The Claude run's own code, pointed at this run. Outcome labels off: every concept is treated alike."""
    os.environ["SHORTCUT"] = "weighted"
    for k in ("LABELS", "WRITTEN13", "NOSHORTCUT"):
        os.environ.pop(k, None)
    import agent_run_v3 as r3
    v2, ar = r3.v2, r3.ar
    v2.TWO_OUTCOMES, v2.PLAIN_OUTCOMES, v2.LABEL_VALUES, v2.LESS_BOX, v2.RENAME = False, True, False, False, {}
    ar.W, ar.OUT, ar.SRC, ar.graphs, ar.TEXT = W, run / "graph", GRAPHS, G, T
    base = v2._concepts

    def concepts():
        ev, pa, assign, name = base()
        for k, c in assign.items():
            if c.startswith("not "):
                assign[k] = c[4:]; SIGN[k[1]] = -1
        other = {i for i, c in ev.items() if c["name"].strip().lower() == "other"}      # as agent_run_v2
        ev = {i: c for i, c in ev.items() if i not in other}
        assign = {k: "E_OTHER" if c in other else c for k, c in assign.items()}
        name = {i: c["name"] for i, c in {**ev, **pa}.items()}
        name["E_NMAC"] = None                     # build() looks this id up; it is unused with the labels off
        return ev, pa, assign, name
    v2.concepts = ar.concepts = concepts
    gr._v2 = lambda: v2
    raw = ar.happened

    def happened(j, v):                           # "failing to X" happened -> X did not happen
        h = raw(j, v)
        return 1 - h if h is not None and SIGN.get(v) == -1 else h
    ar.happened = happened
    from pipeline import matrix
    aggregate = matrix.aggregate

    def signed(outdir, graphs):
        """Write the signs into the files that build() made, then combine. matrix.cells swaps enables and blocks for a pair
        with one member of sign -1. The answers about implied concepts are given for the concept itself, so they are swapped
        here once, and the swap in matrix.cells brings them back."""
        ab = json.load(open(outdir / "abstraction.json"))
        for d in ab["concepts"].values():
            if d["kind"] == "event":
                d["members"] = [[j, v, SIGN.get(v, 1)] for j, v, _ in d["members"]]
        json.dump(ab, open(outdir / "abstraction.json", "w"), indent=1)
        for g in graphs:
            f = outdir / f"{g['id']}__connect.json"; c = json.load(open(f))
            sg = lambda n: SIGN.get(n, 1) if n not in c["new_nodes"] and g["kinds"].get(n, "event") == "event" else 1
            other = {"enables": "blocks", "blocks": "enables", "none": "none"}
            for q in c["asked"]:
                if sg(q["head"]) * sg(q["tail"]) < 0:
                    q["probs"] = {other[r]: p for r, p in q["probs"].items()}
            for e in c["edges"]:
                if sg(e["head"]) * sg(e["tail"]) < 0:
                    e["rel"] = other[e["rel"]]
            json.dump(c, open(f, "w"))
        return aggregate(outdir, graphs)
    matrix.aggregate = signed
    return v2


def story():
    GRAPHS.mkdir(parents=True, exist_ok=True)
    m = gr.model(); py = [sys.executable, str(PIPE / "run.py")]; w = ["--workers", str(gr.WORKERS), "--outdir", str(GRAPHS)]
    env = {**os.environ, "KEV_MODEL": f"llm:{m}", "LLM_URL": gr.URL + "/chat/completions"}
    for a in (["--mode", "chain-nodes", "--backend", "openai", "--model", m, "--base-url", gr.URL, "--texts-file", str(texts), "--max-nodes", "8"],
              ["--mode", "chain-kev", "--kev-url", gr.URL, "--nodes-file", str(GRAPHS / "chain_nodes.json"), "--tag", "gemma-kev"],
              ["--mode", "node-happened", "--kev-url", gr.URL, "--graphs-glob", str(GRAPHS / "*__gemma-kev.chain.json")]):
        subprocess.run(py + a + w, env=env, cwd=PIPE, check=True)


def show():
    ev, pa = gr.wordings(W / "event_wordings.tsv"), gr.wordings(W / "participant_wordings.tsv")
    cut = lambda R: "\n".join("\t".join(r) for r in R[:5]) + "\n..."
    P = {"EVENT CONCEPTS": gr.concepts_prompt(ev[:5]).replace("follows: 5 lines", f"follows: {len(ev)} lines"),
         "PARTICIPANT CONCEPTS": gr.PARTICIPANTS.format(n=len(pa), body=cut(pa)),
         "ASSIGN EVENT PHRASES": gr.ASSIGN.format(nc="<n>", concepts="<the concept list>", body=cut(ev)),
         "IMPLIED + ARROWS": gr.implied_rules() + "\n\nThe JSON:\n<concepts and stories>" + gr.JSON_ONLY}
    (W / "prompts_shown.txt").write_text("\n\n".join(f"######## {k}\n{reword(p)}" for k, p in P.items()))
    print(W / "prompts_shown.txt")


if __name__ == "__main__":
    if step == "story":
        story()
    else:
        G = setup()
        if step == "show":
            show()
        elif step == "group":
            gr.step_concepts(); gr.step_participants(); gr.step_assign(); gr.usage_summary()
        elif step == "implied":
            method(G); gr.step_prep(); gr.step_implied(); gr.usage_summary()
        elif step == "build":
            method(G).build()
        else:
            sys.exit(__doc__)
