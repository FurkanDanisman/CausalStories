"""Exploratory (Furkan, 2026-12-27): the third Claude-agent ASRS run (agent_run_v3.py) with every Claude agent replaced
by Gemma calls on our own server (vLLM on the lab machines, an OpenAI-compatible endpoint). Not the method.

Same inputs as the Claude run (the Gemma + Kev run's nodes, chain arrows and did-it-happen answers), same steps, same
prompts: the general grouping prompt (agents_v2_work/prompt_event_concepts.md), the participant and assignment tasks
the agents were given, and the implied + connect prompt of the third run (agents_v3_work/ic_prompt.md: the method's
questions with probabilities, both NASA labels asked like any other concept). Three changes a plain model call needs:
  - the file an agent would read is pasted into the prompt;
  - phrases are numbered and answered by number (a model without tools cannot check that it copied them exactly);
  - implied + connect goes REPORTS_PER_CALL reports at a time (an agent read ~100 reports and wrote one file).
The script checks every reply and asks again for what is missing.

On the server (model calls):
  python benchmark/asrs/gemma_v3_run.py concepts       one call: the event concept list
  python benchmark/asrs/gemma_v3_run.py participants   participant concepts + every phrase's concept
  python benchmark/asrs/gemma_v3_run.py assign         every event phrase's concept (8 files of phrases)
  python benchmark/asrs/gemma_v3_run.py prep           which concepts are asked in which report (no model call)
  python benchmark/asrs/gemma_v3_run.py implied        implied values + arrows with probabilities
  python benchmark/asrs/gemma_v3_run.py all            the five steps above in order
On the laptop (needs the full run folder of the Gemma + Kev run):
  python benchmark/asrs/gemma_v3_run.py build          -> grid_asrs_crew/asrs_crew_ifr__gemma_v3_story/
  python benchmark/asrs/gemma_v3_run.py plot 0.05 <plot script>
Work files: grid_asrs_crew/gemma_v3_work (raw replies in raw/, tokens and seconds in calls.jsonl).
Server: GEMMA_URL (default http://localhost:8000/v1), GEMMA_MODEL (default: the first model the server lists)."""
import concurrent.futures as cf, glob, json, os, re, sys, threading, time, urllib.request
from pathlib import Path
HERE = Path(__file__).parent; PIPE = HERE.parent.parent
sys.path.insert(0, str(PIPE)); sys.path.insert(0, str(HERE))
G = PIPE / "grid_asrs_crew"
IN2, IN3 = G / "agents_v2_work", G / "agents_v3_work"          # the Claude runs' inputs and prompts: read only
W = G / "gemma_v3_work"; RAW = W / "raw"
OUT = G / "asrs_crew_ifr__gemma_v3_story"
URL = os.environ.get("GEMMA_URL", "http://localhost:8000/v1").rstrip("/")
WORKERS = int(os.environ.get("WORKERS", 16)); REPORTS_PER_CALL = int(os.environ.get("REPORTS_PER_CALL", 10))
LOCK = threading.Lock(); _MODEL = []
JSON_ONLY = "\n\nReply with one JSON object only, no other text."


def _post(path, body=None, timeout=7200):
    req = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer none"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def model():
    if not _MODEL:
        _MODEL.append(os.environ.get("GEMMA_MODEL") or _post("/models")["data"][0]["id"])
    return _MODEL[0]


def call(tag, prompt):
    """One Gemma call, JSON reply. The raw reply is cached in raw/<tag>.json; tokens and seconds go to calls.jsonl."""
    RAW.mkdir(parents=True, exist_ok=True); f = RAW / f"{tag}.json"
    if f.exists():
        return json.load(open(f))
    last = None
    for attempt in range(4):
        try:
            t0 = time.time()
            body = {"model": model(), "temperature": 0.0 if attempt == 0 else 0.5, "messages": [{"role": "user", "content": prompt}],
                    "chat_template_kwargs": {"enable_thinking": False}}      # no thinking (Qwen), as in every other call
            if os.environ.get("JSON_MODE", "1") == "1":
                body["response_format"] = {"type": "json_object"}
            r = _post("/chat/completions", body)
            u = r.get("usage") or {}; ch = r["choices"][0]
            with LOCK:
                with open(W / "calls.jsonl", "a") as c:
                    c.write(json.dumps({"tag": tag, "attempt": attempt, "in": u.get("prompt_tokens"), "out": u.get("completion_tokens"),
                                        "seconds": round(time.time() - t0, 1), "finish": ch.get("finish_reason")}) + "\n")
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (ch["message"].get("content") or "").strip())
            d = json.loads(text)
            json.dump(d, open(f, "w"), indent=1)
            return d
        except Exception as e:
            last = e; print(f"  {tag}: attempt {attempt} failed ({type(e).__name__}: {str(e)[:160]})", flush=True); time.sleep(3)
    raise last


def wordings(f):
    return [l.rstrip("\n").split("\t", 1) for l in open(f) if l.strip()]


# ---------------------------------------------------------------------------------------------------- grouping
def concepts_prompt(rows):
    task = open(IN2 / "prompt_event_concepts.md").read().rstrip()
    last = 'The list ("count<TAB>phrase", most frequent first) is the file event_wordings.tsv in this folder.'
    assert task.endswith(last), "prompt_event_concepts.md changed"
    task = task[:-len(last)].rstrip()
    return (task + "\n\nFollow this task exactly as written and add no rules of your own (in particular: no target number of concepts, "
            "no domain knowledge beyond what the phrases themselves show).\n"
            f'The list follows: {len(rows)} lines "count<TAB>phrase", most frequent first. Read the WHOLE list. Do not sample.\n\n'
            'Output: JSON {"concepts": [{"id": "E001", "name": "...", "definition": "...", "examples": ["..."]}, ...]}\n'
            "Ids E001, E002, ... ; every name unique; every example copied exactly from the list.\n\nThe list:\n"
            + "\n".join(f"{c}\t{w}" for c, w in rows) + JSON_ONLY)


def step_concepts():
    W.mkdir(parents=True, exist_ok=True)
    rows = wordings(IN2 / "event_wordings.tsv")
    cs = call("concepts", concepts_prompt(rows))["concepts"]
    ids = [c["id"] for c in cs]; names = [c["name"] for c in cs]
    assert len(set(ids)) == len(ids), "duplicate ids"
    assert len(set(names)) == len(names), "duplicate names"
    json.dump(cs, open(W / "event_concepts.json", "w"), indent=1)
    print(f"{len(cs)} event concepts")


PARTICIPANTS = """These are participant phrases taken from 1,628 texts. They are safety reports written by airline pilots about a near collision or a conflict with another aircraft. Each phrase is a participant that one text mentions: a person, an organisation, or a thing that acts. The list follows: {n} lines "number<TAB>count<TAB>phrase", most frequent first. Read the WHOLE list. Do not sample.

Group the phrases into participant concepts. The phrases describe the texts at a low level; the concepts describe the same texts at a high level.

THE TEST
The phrases of one concept must play the same role in their texts. It must not matter which of them a text used: the participant does the same kinds of things and the same kinds of things happen to it. The person who writes the text often appears as "I" followed by a role: group by the role, whether or not the participant is the writer.

HOW TO APPLY IT
- Put two phrases in one concept whenever they pass the test. Merge as far as the test allows.
- Differences in wording, abbreviation, spelling, singular or plural, and the names of specific people, places or organisations do not matter.
- Keep two phrases apart whenever they are different kinds of participant or play different roles, so that what they do or what happens to them could differ.

WHAT THE LIST MUST COVER
- Every phrase belongs to exactly one concept. Concepts do not overlap.
- Every phrase that occurs in several texts must fit a concept.
- A phrase that only one text could mention, and that fits no concept, gets the id "P_OTHER".

FOR EACH CONCEPT GIVE a name in capitals (a short plain phrase covering every phrase in the concept and nothing more, abbreviations spelled out, readable by someone who does not know the field) and a definition in one sentence.

Add no rules of your own (no target number of concepts).

Output: JSON {{"concepts": [{{"id": "P01", "name": "...", "definition": "..."}}, ...], "assign": {{"<number of the phrase>": "P01", ...}}}}
EVERY one of the {n} numbers must appear in "assign". Every name unique.

The list:
{body}""" + JSON_ONLY


def _take(d, todo, valid, other, got):
    for k, v in ((d.get("assign") if isinstance(d, dict) else None) or {}).items():
        if str(k).strip().isdigit() and int(k) in todo and (v in valid or v == other):
            got[int(k)] = v
    return [i for i in todo if i not in got]


def step_participants():
    W.mkdir(parents=True, exist_ok=True)
    rows = wordings(IN2 / "participant_wordings.tsv"); n = len(rows)
    num = lambda idx: "\n".join(f"{i}\t{rows[i - 1][0]}\t{rows[i - 1][1]}" for i in idx)
    d = call("participants_r0", PARTICIPANTS.format(n=n, body=num(range(1, n + 1))))
    cs = d["concepts"]; valid = {c["id"] for c in cs}
    assert len({c["name"] for c in cs}) == len(cs), "duplicate names"
    listing = json.dumps(cs, ensure_ascii=False)
    got = {}; todo = _take(d, list(range(1, n + 1)), valid, "P_OTHER", got)
    print(f"participants: {len(cs)} concepts, first reply assigned {len(got)}/{n}")
    for r in range(1, 4):
        if not todo:
            break
        dd = call(f"participants_r{r}", "Assign each participant phrase (taken from safety reports written by airline pilots about a near collision or a "
                  "conflict with another aircraft) to one of these participant concepts. The test: the phrase plays the same role as the concept's other "
                  f"phrases. A phrase that only one text could mention, and that fits no concept, gets \"P_OTHER\".\nConcepts:\n{listing}\n\n"
                  f"Phrases (lines \"number<TAB>count<TAB>phrase\"):\n{num(todo)}\n\n"
                  "Output: JSON {\"assign\": {\"<number of the phrase>\": \"<concept id>\", ...}} with EVERY number of the list." + JSON_ONLY)
        todo = _take(dd, todo, valid, "P_OTHER", got)
    print(f"participants: {n - len(todo)}/{n} assigned after asking again, {len(todo)} -> P_OTHER")
    json.dump({"concepts": cs, "assign": {rows[i - 1][1]: got.get(i, "P_OTHER") for i in range(1, n + 1)}},
              open(W / "participant_groups.json", "w"), indent=1)


ASSIGN = """Assign each event phrase to one concept. The concepts are listed first ({nc} concepts, each with id, name, definition saying what is in and what is NOT, and examples). Read them fully first. The phrases follow (lines "number<TAB>count<TAB>phrase"; the phrases are events taken from safety reports written by airline pilots about a near collision or a conflict with another aircraft). Read the whole list.
For every phrase choose the single concept whose definition it fits. The test: the phrase works the same way as the concept's other phrases (same kinds of causes, same kinds of outcomes); respect the "not" parts of the definitions; wording, tense, abbreviations, names, places and numbers do not matter. Judge what the words mean, not whether the event happened. If no concept fits, use "E_OTHER" (do not stretch a concept to fit; do not use the concept named "Other", use "E_OTHER").
Decide each phrase by reading it.
Output: JSON {{"assign": {{"<number of the phrase>": "<concept id>", ...}}}} with EVERY number of the list.

Concepts:
{concepts}

Phrases:
{body}""" + JSON_ONLY


def step_assign():
    cs = json.load(open(W / "event_concepts.json")); valid = {c["id"] for c in cs}; listing = json.dumps(cs, ensure_ascii=False, indent=0)

    def one(b):
        rows = wordings(IN2 / f"ev_batch_{b}.tsv"); got = {}; todo = list(range(1, len(rows) + 1))
        for r in range(4):
            if not todo:
                break
            body = "\n".join(f"{i}\t{rows[i - 1][0]}\t{rows[i - 1][1]}" for i in todo)
            todo = _take(call(f"assign_{b}_r{r}", ASSIGN.format(nc=len(cs), concepts=listing, body=body)), todo, valid, "E_OTHER", got)
        for i in todo:
            got[i] = "E_OTHER"
        json.dump({rows[i - 1][1]: got[i] for i in sorted(got)}, open(W / f"ev_assign_{b}.json", "w"), indent=1)
        return b, len(rows), len(todo), sum(1 for v in got.values() if v == "E_OTHER")
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for b, n, miss, o in ex.map(one, range(len(glob.glob(str(IN2 / "ev_batch_*.tsv"))))):
            print(f"phrases file {b}: {n} phrases, {o} E_OTHER ({miss} of them never answered validly)", flush=True)


# ---------------------------------------------------------------------------------------------------- implied + connect
def _v2():
    """agent_run_v2 pointed at this run, with the third run's settings (both NASA labels are ordinary concepts)."""
    import agent_run_v2 as v2
    v2.ar.W = W
    v2.TWO_OUTCOMES, v2.PLAIN_OUTCOMES, v2.LESS_BOX, v2.RENAME = True, True, False, {}
    return v2


def step_prep():
    """As agent_run_v3.prep (same code), on this run's grouping."""
    ar = _v2().ar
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
    defs = {i: {"name": ev[i]["name"], "definition": ev[i]["definition"] if "definition" in ev[i] else ev[i]["description"]}   # one model named the field "description"
            for i in freq}
    for b in range(ar.N_BATCH):
        json.dump({"concepts": defs, "reports": rows[b::ar.N_BATCH]}, open(W / f"ic_batch_{b:02d}.json", "w"), indent=1)
    print(f"wrote {ar.N_BATCH} files of ~{len(rows) // ar.N_BATCH} reports; asked values in all: {sum(len(r['ask']) for r in rows)}")


def implied_rules():
    t = open(IN3 / "ic_prompt.md").read()
    for a, b in (("Input: BATCH_FILE, a JSON file ", "Input: the JSON below, "), ("Read the whole file. Read EVERY", "Read EVERY"),
                 ("Write JSON to OUT_FILE:", "Reply with JSON:"), ("with every report of the batch and", "with every report and")):
        assert t.count(a) == 1, a
        t = t.replace(a, b)
    i = t.index("Verify with a script that:"); assert i > 0
    return t[:i].rstrip()


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x <= 1


def clean_report(rep, v):
    """One report's reply -> {"implied": {asked id: [3 probabilities]}, "arrows": [[head, tail, 3 probabilities]]}, or
    None if it does not answer every asked id."""
    if not (isinstance(v, dict) and isinstance(v.get("implied"), dict)):
        return None
    imp = {k: [float(x) for x in tr] for k, tr in v["implied"].items()
           if k in rep["ask"] and isinstance(tr, list) and len(tr) == 3 and all(_num(x) for x in tr) and sum(tr) > 0}
    if len(imp) < len(rep["ask"]):
        return None
    arrows = [a for a in (v.get("arrows") or []) if isinstance(a, list) and len(a) == 5 and isinstance(a[0], str) and isinstance(a[1], str)
              and all(_num(x) for x in a[2:]) and sum(a[2:]) > 0]
    return {"implied": imp, "arrows": arrows}


def step_implied():
    rules = implied_rules()

    def one(job):
        b, k, batch, ids = job; reps = {r["id"]: r for r in batch["reports"]}
        got = {}; todo = list(ids)
        for r in range(3):
            if not todo:
                break
            body = json.dumps({"concepts": batch["concepts"], "reports": [reps[j] for j in todo]}, ensure_ascii=False)
            try:
                d = call(f"implied_{b}_{k:03d}_r{r}", rules + "\n\nThe JSON:\n" + body + JSON_ONLY)
            except Exception as e:
                print(f"  implied {b} part {k} round {r}: no valid reply ({type(e).__name__})", flush=True); continue
            for j in todo:
                c = clean_report(reps[j], d.get(j) if isinstance(d, dict) else None)
                if c:
                    got[j] = c
            todo = [j for j in todo if j not in got]
        return b, got, todo
    jobs = []
    for f in sorted(glob.glob(str(W / "ic_batch_*.json"))):
        b = Path(f).stem.split("_")[-1]; batch = json.load(open(f)); ids = [r["id"] for r in batch["reports"]]
        jobs += [(b, k, batch, ids[i:i + REPORTS_PER_CALL]) for k, i in enumerate(range(0, len(ids), REPORTS_PER_CALL))]
    print(f"{len(jobs)} calls of up to {REPORTS_PER_CALL} reports, {WORKERS} at a time", flush=True)
    out, missing, done = {}, [], 0
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for b, got, todo in ex.map(one, jobs):
            out.setdefault(b, {}).update(got); missing += todo; done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} calls done, {sum(len(x) for x in out.values())} reports answered, {len(missing)} without a full reply", flush=True)
    for b, got in out.items():
        json.dump(got, open(W / f"implied_connect_{b}.json", "w"), indent=1)
    json.dump(missing, open(W / "implied_missing.json", "w"))
    tr = [t for g in out.values() for v in g.values() for t in v["implied"].values()]
    top = [max(range(3), key=lambda i: t[i]) for t in tr]
    print(f"reports answered {sum(len(x) for x in out.values())}, without a full reply after 3 rounds {len(missing)}")
    if tr:
        print(f"asked values {len(tr)}: happened {top.count(0) / len(tr):.0%}, not happened {top.count(1) / len(tr):.0%}, cannot tell {top.count(2) / len(tr):.0%}; "
              f"arrows written {sum(len(v['arrows']) for g in out.values() for v in g.values())}")


def usage_summary():
    f = W / "calls.jsonl"
    if f.exists():
        R = [json.loads(l) for l in open(f)]
        print(f"calls {len(R)}, tokens in {sum(r['in'] or 0 for r in R)}, out {sum(r['out'] or 0 for r in R)}, "
              f"seconds summed over calls {sum(r['seconds'] for r in R):.0f}, replies cut by length {sum(1 for r in R if r['finish'] == 'length')}")


# ---------------------------------------------------------------------------------------------------- laptop: build
def _r3():
    """agent_run_v3 as used for the story graph of the Claude run (outcome values from NASA's label, arrows weighted as
    without labels, shortcut check with all reports weighted by group size), pointed at this run's folders."""
    os.environ["LABELS"] = "2"; os.environ["SHORTCUT"] = "weighted"
    os.environ.pop("WRITTEN13", None); os.environ.pop("NOSHORTCUT", None)      # the 13 written-only pairs name Claude's concepts
    import agent_run_v3 as r3
    r3.ar.W, r3.ar.OUT = W, OUT
    r3.wv._W.clear(); r3.wv._WA.clear()
    return r3


if __name__ == "__main__":
    step = sys.argv[1]
    steps = {"concepts": step_concepts, "participants": step_participants, "assign": step_assign, "prep": step_prep, "implied": step_implied}
    if step == "all":
        for s in ("concepts", "participants", "assign", "prep", "implied"):
            print(f"=== {s} ===", flush=True); steps[s]()
        usage_summary()
    elif step in steps:
        steps[step](); usage_summary()
    elif step == "build":
        _r3().v2.build()
    elif step == "plot":
        import runpy
        _r3(); cut, script = sys.argv[2], sys.argv[3]
        sys.argv = [script, f"--cut={cut}"]
        runpy.run_path(script, run_name="__main__")
