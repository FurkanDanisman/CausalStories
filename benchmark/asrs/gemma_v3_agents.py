"""Exploratory (Furkan, 2026-12-27): the third Claude-agent ASRS run with Gemma working as an AGENT, the way the
Claude agents worked. Not the method.

Each Claude agent got a task text and tools: it opened the files itself, read them in parts, wrote its result to a file,
ran a check on it and corrected it. Here Gemma (our own vLLM server) gets the same task texts, word for word (only
the folder names differ), and the same three tools: Read (a file, in parts), Write (a file) and Bash (to run a
small script, e.g. the check the task asks for). Nothing is pasted into a prompt and nothing is numbered. This
script is the loop that carries Gemma's tool requests to the files and back, and the checks an orchestrator makes
when an agent says it is done (the file exists and is complete; if not, the agent is told what is missing).

On the server:
  python benchmark/asrs/gemma_v3_agents.py grouping   2 agents: event concepts; participant concepts and phrases
  python benchmark/asrs/gemma_v3_agents.py assign     8 agents: every event phrase's concept
  python benchmark/asrs/gemma_v3_agents.py prep       which concepts are asked in which report (no model)
  python benchmark/asrs/gemma_v3_agents.py implied    16 agents: implied values + arrows with probabilities
  python benchmark/asrs/gemma_v3_agents.py all
On the laptop:
  python benchmark/asrs/gemma_v3_agents.py build | plot 0.05 <plot script>
Work folder: grid_asrs_crew/gemma_agents_work (every agent's full transcript in transcripts/, tokens in calls.jsonl).
Server: GEMMA_URL (default http://localhost:8011/v1); it must run with --enable-auto-tool-choice --tool-call-parser gemma4."""
import concurrent.futures as cf, glob, json, os, shutil, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path
HERE = Path(__file__).parent; PIPE = HERE.parent.parent
sys.path.insert(0, str(PIPE)); sys.path.insert(0, str(HERE))
import gemma_v3_run as base                                                     # noqa: E402
G = PIPE / "grid_asrs_crew"
W = G / "gemma_agents_work"; OUT = G / "asrs_crew_ifr__gemma_v3_agents_story"
base.W, base.OUT = W, OUT
URL = os.environ.get("GEMMA_URL", "http://localhost:8011/v1").rstrip("/")
MAX_TURNS = int(os.environ.get("MAX_TURNS", 600)); KEEP_TOKENS = int(os.environ.get("KEEP_TOKENS", 90000))
FIXES = int(os.environ.get("FIXES", 3)); LOCK = threading.Lock(); _MODEL = []

SYSTEM = ("You are an agent that completes a task on files, working by yourself. You have three tools: Read (read a file, in parts), "
          "Write (write a file) and Bash (run a shell command, for example a small Python script). Use the tools to do the task step by step. "
          "Take as many steps as the task needs. When the task is completely done, answer in plain text without calling a tool.")
TOOLS = [
    {"type": "function", "function": {"name": "Read", "description": "Read a text file. Returns its lines with line numbers. Long files: read in parts with offset and limit.",
     "parameters": {"type": "object", "properties": {"file_path": {"type": "string", "description": "absolute path"},
                                                      "offset": {"type": "integer", "description": "first line to return, counted from 1 (default 1)"},
                                                      "limit": {"type": "integer", "description": "number of lines to return (default 2000)"}}, "required": ["file_path"]}}},
    {"type": "function", "function": {"name": "Write", "description": "Write a text file, replacing it if it exists.",
     "parameters": {"type": "object", "properties": {"file_path": {"type": "string", "description": "absolute path"}, "content": {"type": "string"}},
                    "required": ["file_path", "content"]}}},
    {"type": "function", "function": {"name": "Bash", "description": "Run a shell command (e.g. python3 script.py) and return its output. No network.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]
BLOCKED = ("rm -rf", "sudo", "curl ", "wget ", "ssh ", "scp ", "pip ", "git ", "kill", "shutdown", "chmod", "chown", "mkfs", "dd ", "nohup", "/mfs1", "~/", "$HOME")


def _post(path, body=None, timeout=3600):
    req = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def model():
    if not _MODEL:
        _MODEL.append(os.environ.get("GEMMA_MODEL") or _post("/models")["data"][0]["id"])
    return _MODEL[0]


def chat(messages):
    """One model turn. Returns (assistant message, usage, finish reason). `chat` is replaced in the tests."""
    r = _post("/chat/completions", {"model": model(), "messages": messages, "tools": TOOLS, "tool_choice": "auto"})
    return r["choices"][0]["message"], r.get("usage") or {}, r["choices"][0].get("finish_reason")


# ------------------------------------------------------------------------------------------------------- tools
def _inside(p, roots):
    p = Path(p).resolve()
    return any(p == r or r in p.parents for r in (Path(x).resolve() for x in roots))


def tool(name, a, read_roots, write_roots, cwd):
    try:
        if name == "Read":
            p = a["file_path"]
            if not _inside(p, read_roots):
                return f"Error: {p} is outside the folders of this task."
            lines = open(p, encoding="utf-8", errors="replace").read().split("\n")
            if lines and lines[-1] == "":
                lines.pop()
            off = max(1, int(a.get("offset") or 1)); lim = max(1, int(a.get("limit") or 2000)); out, size = [], 0
            for i in range(off, min(len(lines), off + lim - 1) + 1):
                s = f"{i}\t{lines[i - 1]}"; size += len(s) + 1
                if size > 60000 and out:
                    out.append(f"[stopped before line {i}: this part is long. Continue with offset={i}. The file has {len(lines)} lines.]"); break
                out.append(s)
            else:
                out.append(f"[end of this part; the file has {len(lines)} lines]")
            return "\n".join(out)
        if name == "Write":
            p = a["file_path"]
            if not _inside(p, write_roots):
                return f"Error: you may write only to your output file and your own folder, not to {p}."
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            open(p, "w", encoding="utf-8").write(a["content"])
            return f"Wrote {p} ({len(a['content'])} characters)."
        if name == "Bash":
            c = a["command"]
            if any(b in c for b in BLOCKED):
                return "Error: this command is not allowed here (no network, no deleting, no system commands). Use python3 for scripts."
            r = subprocess.run(c, shell=True, cwd=cwd, capture_output=True, text=True, timeout=600)
            o = (r.stdout + ("\n[stderr]\n" + r.stderr if r.stderr.strip() else "")).strip() or "(no output)"
            return (o[:20000] + "\n[output cut]" if len(o) > 20000 else o) + f"\n[exit code {r.returncode}]"
        return f"Error: unknown tool {name}."
    except subprocess.TimeoutExpired:
        return "Error: the command ran longer than 10 minutes and was stopped."
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


def trim(messages, used):
    """When the conversation nears the model's window, the oldest tool outputs and written contents are replaced by a
    note (the agent can read a file again). The task text and the most recent turns are always kept."""
    if not used or used < KEEP_TOKENS:
        return
    size = lambda m: len(json.dumps(m)) / 3.5
    total = sum(size(m) for m in messages)
    for m in messages[2:-8]:
        if total < KEEP_TOKENS * 0.6:
            break
        before = size(m)
        if m["role"] == "tool" and len(m["content"]) > 400:
            m["content"] = "[earlier tool output removed to save space; read the file again if you need it]"
        elif m["role"] == "assistant":
            for tc in m.get("tool_calls") or []:
                if len(tc["function"]["arguments"]) > 800:
                    try:
                        arg = json.loads(tc["function"]["arguments"])
                    except Exception:
                        arg = {}
                    arg = {k: (v if len(str(v)) < 300 else "[removed to save space; it was written to the file]") for k, v in arg.items()}
                    tc["function"]["arguments"] = json.dumps(arg)
        total -= before - size(m)


def run_agent(tag, task, read_roots, write_roots, cwd, check):
    """One agent: task -> tool loop -> plain answer. Then `check()` (None = fine, else what is wrong); if something is
    wrong the agent is told and continues, up to FIXES times. Returns the final problem (None if the result is fine)."""
    T = W / "transcripts"; T.mkdir(parents=True, exist_ok=True); Path(cwd).mkdir(parents=True, exist_ok=True)
    done = T / f"{tag}.done"
    if done.exists():
        return check()
    log = open(T / f"{tag}.jsonl", "a")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    fixes, used, problem, t0 = 0, 0, "the agent did not finish", time.time()
    for turn in range(MAX_TURNS):
        trim(messages, used)
        try:
            msg, usage, finish = chat(messages)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:300]
            print(f"  {tag}: turn {turn}: server said {e.code}: {body}", flush=True)
            if e.code == 400 and len(messages) > 12:                       # too long for the window: trim harder, try again
                used = KEEP_TOKENS * 3; trim(messages, used); used = 0; continue
            time.sleep(10); continue
        except Exception as e:
            print(f"  {tag}: turn {turn}: {type(e).__name__}: {str(e)[:200]}", flush=True); time.sleep(10); continue
        used = usage.get("prompt_tokens") or 0
        with LOCK:
            with open(W / "calls.jsonl", "a") as c:
                c.write(json.dumps({"tag": tag, "turn": turn, "in": used, "out": usage.get("completion_tokens"), "finish": finish,
                                    "seconds": round(time.time() - t0, 1)}) + "\n")
        calls = msg.get("tool_calls") or []
        a = {"role": "assistant", "content": msg.get("content") or ""}
        if calls:
            a["tool_calls"] = [{"id": tc.get("id") or f"call_{turn}_{i}", "type": "function",
                                "function": {"name": tc["function"]["name"], "arguments": tc["function"].get("arguments") or "{}"}} for i, tc in enumerate(calls)]
        messages.append(a); log.write(json.dumps(a) + "\n"); log.flush()
        if calls:
            for tc in a["tool_calls"]:
                try:
                    args = json.loads(tc["function"]["arguments"]); args = args if isinstance(args, dict) else {}
                    res = tool(tc["function"]["name"], args, read_roots, write_roots, cwd)
                except Exception as e:
                    res = f"Error: the tool arguments were not valid JSON ({e}). Call the tool again."
                m = {"role": "tool", "tool_call_id": tc["id"], "content": res}
                messages.append(m); log.write(json.dumps(m)[:3000] + "\n")
            continue
        if finish == "length":
            m = {"role": "user", "content": "Your last message was cut off because it was too long. Continue the task; write long results to files in smaller parts."}
            messages.append(m); continue
        problem = check()
        if problem is None or fixes >= FIXES:
            break
        fixes += 1
        m = {"role": "user", "content": f"The task is not complete yet. A check of your output found: {problem}\nFix this, then run the verification again and reply as the task says."}
        messages.append(m); log.write(json.dumps(m) + "\n")
    log.close()
    if problem is None:
        done.write_text(f"turns {turn + 1}, seconds {time.time() - t0:.0f}\n")
    print(f"  {tag}: {'done' if problem is None else 'NOT COMPLETE: ' + str(problem)[:200]} (turns {turn + 1}, fixes asked {fixes}, {time.time() - t0:.0f} s)", flush=True)
    return problem


def run_all(jobs, workers):
    with cf.ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda j: run_agent(*j), jobs))


# ------------------------------------------------------------------------------------------------------- tasks
def _load(f):
    try:
        return json.load(open(f)), None
    except FileNotFoundError:
        return None, f"the file {Path(f).name} does not exist"
    except Exception as e:
        return None, f"the file {Path(f).name} is not valid JSON ({e})"


def setup():
    W.mkdir(parents=True, exist_ok=True)
    for f in ["event_wordings.tsv", "participant_wordings.tsv", "prompt_event_concepts.md"] + [f"ev_batch_{b}.tsv" for b in range(8)]:
        if not (W / f).exists():
            shutil.copy(base.IN2 / f, W / f)
    if not (W / "ic_prompt.md").exists():
        shutil.copy(base.IN3 / "ic_prompt.md", W / "ic_prompt.md")


def phrases(f):
    return [w for _, w in base.wordings(f)]


# Furkan, 2026-12-27: the two outcomes are stated as different (Gemma merged them twice; Claude kept them apart unasked)
OUTCOMES = ("near midair collision", "airborne conflict")
OUTCOME_LINE = ('Two phrases of the list, "near midair collision" and "airborne conflict", are the two outcome labels that the texts were filed under. '
                "They are different outcomes and must be two separate concepts.")


def check_concepts():
    cs, err = _load(W / "event_concepts.json")
    if err:
        return err
    if not (isinstance(cs, list) and cs and all(isinstance(c, dict) and c.get("id") and c.get("name") and c.get("definition") for c in cs)):
        return 'event_concepts.json must be a JSON list of {"id", "name", "definition", "examples"}'
    if len({c["id"] for c in cs}) < len(cs) or len({c["name"] for c in cs}) < len(cs):
        return "ids and names must be unique"
    have = set(phrases(W / "event_wordings.tsv"))
    both = [c["name"] for c in cs if set(OUTCOMES) <= set(c.get("examples") or [])]
    if both:
        return f'the concept "{both[0]}" has both outcome labels as examples; "near midair collision" and "airborne conflict" must be two separate concepts'
    bad = [e for c in cs for e in (c.get("examples") or []) if e not in have]
    return f"{len(bad)} examples do not occur verbatim in event_wordings.tsv, e.g. {bad[:5]}" if bad else None


def check_participants():
    d, err = _load(W / "participant_groups.json")
    if err:
        return err
    if not (isinstance(d, dict) and isinstance(d.get("concepts"), list) and isinstance(d.get("assign"), dict)):
        return 'participant_groups.json must be {"concepts": [...], "assign": {...}}'
    ids = {c.get("id") for c in d["concepts"]} | {"P_OTHER"}; have = set(phrases(W / "participant_wordings.tsv"))
    if len({c.get("name") for c in d["concepts"]}) < len(d["concepts"]):
        return "concept names must be unique"
    miss = have - set(d["assign"]); extra = set(d["assign"]) - have; bad = [k for k, v in d["assign"].items() if v not in ids]
    if miss or extra or bad:
        return (f'{len(miss)} phrases of the file are missing in "assign" (e.g. {sorted(miss)[:5]}), {len(extra)} keys are not phrases of the file '
                f"(e.g. {sorted(extra)[:5]}), {len(bad)} values are not a concept id or P_OTHER")
    return None


def check_assign(b):
    def check():
        d, err = _load(W / f"ev_assign_{b}.json")
        if err:
            return err
        if not isinstance(d, dict):
            return "the file must be a JSON object {phrase: concept id}"
        ids = {c["id"] for c in json.load(open(W / "event_concepts.json"))} | {"E_OTHER"}; have = set(phrases(W / f"ev_batch_{b}.tsv"))
        miss = have - set(d); extra = set(d) - have; bad = [k for k, v in d.items() if v not in ids]
        if set(OUTCOMES) <= have and not miss and (d[OUTCOMES[0]] == d[OUTCOMES[1]] or "E_OTHER" in (d[OUTCOMES[0]], d[OUTCOMES[1]])):
            return '"near midair collision" and "airborne conflict" are the two outcome labels: each must be assigned to its own concept (two different concepts, not E_OTHER)'
        if miss or extra or bad:
            return (f"{len(miss)} phrases of the file are missing (e.g. {sorted(miss)[:5]}), {len(extra)} keys are not phrases of the file "
                    f"(e.g. {sorted(extra)[:5]}), {len(bad)} values are not a concept id or E_OTHER")
        return None
    return check


def check_implied(b):
    def check():
        d, err = _load(W / f"implied_connect_{b}.json")
        if err:
            return err
        if not isinstance(d, dict):
            return "the file must be a JSON object {report id: {implied, arrows}}"
        reps = json.load(open(W / f"ic_batch_{b}.json"))["reports"]
        miss = [r["id"] for r in reps if base.clean_report(r, d.get(r["id"])) is None]
        if miss:
            return (f"{len(miss)} of {len(reps)} reports are missing or do not have a valid probability triple for every asked id "
                    f"(e.g. {miss[:5]}). Every report of the batch and every asked id must be present.")
        return None
    return check


def step_grouping():
    setup(); w = str(W)
    t1 = f"""Work only in the folder {w} .

Read the file prompt_event_concepts.md in that folder: it is your task, follow it exactly as written and add no rules of your own (in particular: no target number of concepts, no domain knowledge beyond what the phrases themselves show).
The phrase list is event_wordings.tsv in the same folder: {len(phrases(W / 'event_wordings.tsv')):,} lines "count<TAB>phrase", most frequent first. Read the WHOLE file (use Read with offset/limit, e.g. 2000 lines per call). Do not sample.
{OUTCOME_LINE}

Output: write JSON to event_concepts.json in that folder:
[{{"id": "E001", "name": "...", "definition": "...", "examples": ["..."]}}, ...]
Ids E001, E002, ... ; every name unique. Verify with a script that the file is valid JSON, ids and names are unique, and every example occurs verbatim in event_wordings.tsv.
Do not modify any other file. Reply with: the number of concepts, and the 30 concepts you expect to be most frequent."""
    n = len(phrases(W / "participant_wordings.tsv"))
    t2 = f"""Work only in the folder {w} .

These are participant phrases taken from 1,628 texts. They are safety reports written by airline pilots about a near collision or a conflict with another aircraft. Each phrase is a participant that one text mentions: a person, an organisation, or a thing that acts. The list is participant_wordings.tsv in that folder: {n:,} lines "count<TAB>phrase", most frequent first. Read the WHOLE file. Do not sample.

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

Output: write JSON to participant_groups.json in that folder:
{{"concepts": [{{"id": "P01", "name": "...", "definition": "..."}}, ...], "assign": {{"<exact phrase as in the file>": "P01", ...}}}}
EVERY one of the {n:,} phrases must appear in "assign", spelled exactly as in the file (copy, do not retype). Every name unique. Verify with a script that the key set of "assign" equals the file's phrase set and every value is a concept id or "P_OTHER".
Do not modify any other file. Reply with the number of concepts and each concept name with how many phrases it got."""
    res = run_all([("concepts", t1, [W], [W / "event_concepts.json", W / "scratch" / "concepts"], str(W / "scratch" / "concepts"), check_concepts),
                   ("participants", t2, [W], [W / "participant_groups.json", W / "scratch" / "participants"], str(W / "scratch" / "participants"), check_participants)], 2)
    if not any(res):
        print(f"{len(json.load(open(W / 'event_concepts.json')))} event concepts, {len(json.load(open(W / 'participant_groups.json'))['concepts'])} participant concepts")
    return res


def step_assign():
    w = str(W); nc = len(json.load(open(W / "event_concepts.json"))); jobs = []
    for b in range(8):
        t = f"""Work only in {w} . Assign each event phrase to one concept. Concepts: event_concepts.json in that folder ({nc} concepts, each with id, name, definition saying what is in and what is NOT, and examples). Read it fully first. Phrases: ev_batch_{b}.tsv in that folder (lines "count<TAB>phrase"; the phrases are events taken from safety reports written by airline pilots about a near collision or a conflict with another aircraft). Read the whole file.
For every phrase choose the single concept whose definition it fits. The test: the phrase works the same way as the concept's other phrases (same kinds of causes, same kinds of outcomes); respect the "not" parts of the definitions; wording, tense, abbreviations, names, places and numbers do not matter. Judge what the words mean, not whether the event happened. If no concept fits, use "E_OTHER" (do not stretch a concept to fit; do not use the concept named "Other", use "E_OTHER").
{OUTCOME_LINE if b == 0 else ""}
Decide each phrase by reading it; you may write a script to produce the JSON from your decisions, but do not assign by keyword rules alone without checking the result line by line.
Write JSON {{"<exact phrase as in the file>": "<concept id>", ...}} with EVERY phrase of the file (copy phrases exactly; verify with a script that the key set equals the file's phrase set and every value is a concept id or "E_OTHER") to ev_assign_{b}.json in that folder. Do not modify any other file. Reply only with: number assigned, number E_OTHER, and up to 10 phrases you found hardest."""
        own = W / "scratch" / f"assign_{b}"
        jobs.append((f"assign_{b}", t, [W], [W / f"ev_assign_{b}.json", own], str(own), check_assign(b)))
    res = run_all(jobs, 8)
    for b in range(8):
        d, _ = _load(W / f"ev_assign_{b}.json")
        print(f"phrases file {b}: " + (f"{len(d)} phrases, {sum(1 for v in d.values() if v == 'E_OTHER')} E_OTHER" if isinstance(d, dict) else "no valid file"))
    return res


def step_implied():
    w = str(W); jobs = []
    for f in sorted(glob.glob(str(W / "ic_batch_*.json"))):
        b = Path(f).stem.split("_")[-1]; own = W / "scratch" / f"v3_{b}"
        t = f"""Follow the instructions in {w}/ic_prompt.md exactly. Read that file fully first.

BATCH_FILE = {w}/ic_batch_{b}.json
OUT_FILE = {w}/implied_connect_{b}.json

Rules for this job:
- You must read every report text yourself and judge each answer from the text. Do not produce answers with keyword rules, regular expressions or any script that decides answers; a script may only assemble and check the JSON you decided on.
- Work through the batch in chunks of about 10 reports (the file is large; read it in parts), and keep your answers for each chunk in a partial file so nothing is lost.
- Put any helper script or partial file only in your own folder {own}/ (create it). Other agents work on other batches at the same time; never touch their files, and never modify anything except OUT_FILE and your own folder.
- Asked ids look like "E005" or "E_NMAC" or "E_CONFLICT"; write a new node by exactly that id, and an own concept by its exact name from own_concepts.
- Do not use the network or any paid service.
Finish by running the verification the instructions ask for, then reply as the instructions say."""
        jobs.append((f"implied_{b}", t, [W], [W / f"implied_connect_{b}.json", own], str(own), check_implied(b)))
    res = run_all(jobs, int(os.environ.get("WORKERS", 16)))
    tr, arrows, reps, miss = [], 0, 0, 0
    for f in sorted(glob.glob(str(W / "ic_batch_*.json"))):
        b = Path(f).stem.split("_")[-1]; d, _ = _load(W / f"implied_connect_{b}.json"); d = d if isinstance(d, dict) else {}
        clean = {}
        for r in json.load(open(f))["reports"]:
            c = base.clean_report(r, d.get(r["id"]))
            if c:
                clean[r["id"]] = c; tr += list(c["implied"].values()); arrows += len(c["arrows"]); reps += 1
            else:
                miss += 1
        if d:
            json.dump(d, open(W / "scratch" / f"implied_connect_{b}.as_written.json", "w"))
            json.dump(clean, open(W / f"implied_connect_{b}.json", "w"), indent=1)
    top = [max(range(3), key=lambda i: t[i]) for t in tr]
    print(f"reports with a full answer {reps}, without {miss}")
    if tr:
        print(f"asked values {len(tr)}: happened {top.count(0) / len(tr):.0%}, not happened {top.count(1) / len(tr):.0%}, cannot tell {top.count(2) / len(tr):.0%}; arrows written {arrows}")
    return res


def summary():
    f = W / "calls.jsonl"
    if f.exists():
        R = [json.loads(l) for l in open(f)]
        print(f"model turns {len(R)}, tokens read {sum(r['in'] or 0 for r in R):,}, tokens written {sum(r['out'] or 0 for r in R):,}")


if __name__ == "__main__":
    step = sys.argv[1]
    if step in ("grouping", "assign", "prep", "implied", "all"):
        for s in (("grouping", "assign", "prep", "implied") if step == "all" else (step,)):
            print(f"=== {s} ===", flush=True)
            res = {"grouping": step_grouping, "assign": step_assign, "prep": base.step_prep, "implied": step_implied}[s]()
            if s in ("grouping", "assign") and any(res or []):
                print(f"stopped after {s}: an agent's result is not complete (see above)"); break
        summary()
    elif step == "build":
        base._r3().v2.build()
    elif step == "plot":
        import runpy
        base._r3(); cut, script = sys.argv[2], sys.argv[3]
        sys.argv = [script, f"--cut={cut}"]
        runpy.run_path(script, run_name="__main__")
