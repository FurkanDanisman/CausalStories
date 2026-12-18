"""Replay test of the choice-form grouping (pipeline/merge_choice.py) on the nodes the first choice-form run
(grid_choice) grouped differently from the reported run (grid_results), in the runs whose score dropped.
For a node v of story j that the reported run put into an existing group O: the corresponding group is the group of
the choice-form run, as it stood before story j, that shares the most (story, node) members with O; the target sign
is v's sign in O, carried over through the shared members. A case is a "failure" when the first choice-form run did
not put v there with that sign; an "agreement" otherwise (a sample of these checks the new questions do not break
what worked). Each case holds the questions as the current merge_choice.py builds them at that point (the choice
question over the candidate groups and the old question for each candidate), so the job only asks them.
Writes benchmark/choice_replay/cases_<generator>.json.   Usage: python benchmark/choice_replay/make_cases.py"""
import collections, json, random, sys
from pathlib import Path
HERE = Path(__file__).parent; PIPE = HERE.parent.parent
sys.path.insert(0, str(PIPE))
from pipeline import merge_choice as M, prompts                    # noqa: E402

RUNS = ["addiction__qwen__llm", "addiction__llama70__llm", "mental_health__qwen__llm", "mental_health__gptoss__llm",
        "eyewitness__gemma__llm", "eyewitness__qwen__llm"]
N_AGREE = 60                                                        # agreements sampled per run
model = M.load_model(); emb = {}
out = collections.defaultdict(list)
for r in RUNS:
    old = json.load(open(PIPE / "grid_results" / r / "abstraction.json"))
    new = json.load(open(PIPE / "grid_choice" / r / "abstraction.json"))
    order = list(new["table"]); pos = {j: i for i, j in enumerate(order)}
    G = {}
    for f in (PIPE / "grid_choice" / r).glob("*__gemma-kev.chain.json"):
        x = json.load(open(f)); G[x["id"]] = x
    def groups_of(abst):
        gs = []
        for name, d in abst["concepts"].items():
            mem = sorted(([pos[m[0]], m[0], m[1], m[2]] for m in d["members"]), key=lambda x: x[0])
            gs.append({"name": name, "kind": d["kind"], "f": mem[0][0], "mem": mem})
        return gs
    OG, NG = groups_of(old), groups_of(new)
    where = lambda gs: {(m[1], m[2]): (gi, m[3]) for gi, g in enumerate(gs) for m in g["mem"]}
    wo, wn = where(OG), where(NG)
    embed_all = sorted({m[2] for g in NG for m in g["mem"]}); M.embed(model, emb, embed_all)
    fails, agrees = [], []
    for (j, v), (ogi, s_old) in wo.items():
        p = pos[j]
        if OG[ogi]["f"] >= p: continue                              # v founded its old group: no existing group to join
        before = lambda g: [m for m in g["mem"] if m[0] < p]
        Oset = {(m[1], m[2]): m[3] for m in before(OG[ogi])}
        best, ov, sign = None, 0, 0
        for gi, g in enumerate(NG):
            if g["f"] >= p: continue
            sh = [(Oset[(m[1], m[2])] * m[3]) for m in before(g) if (m[1], m[2]) in Oset]
            if len(sh) > ov: best, ov, sign = gi, len(sh), (1 if sum(sh) >= 0 else -1) * s_old
        if best is None: continue
        ngi, s_new = wn[(j, v)]
        actual = (ngi, s_new) if NG[ngi]["f"] < p else ("new", 1)
        case = dict(run=r, story=j, node=v, kind=NG[best]["kind"], target=NG[best]["name"], target_sign=sign,
                    first_run=("new group" if actual[0] == "new" else NG[actual[0]]["name"]), first_run_sign=actual[1])
        (fails if actual != (best, sign) else agrees).append((case, p, best))
    random.Random(0).shuffle(agrees)
    gen = r.split("__")[1]
    for lst, label in ((fails, "failure"), (agrees[:N_AGREE], "agreement")):
        for case, p, best in lst:
            state = [{"kind": g["kind"], "name": g["name"], "members": [[m[1], m[2], m[3]] for m in g["mem"] if m[0] < p]}
                     for g in NG if g["f"] < p]
            v = case["node"]; M.embed(model, emb, [v])
            cand = M.candidates(v, case["kind"], state, emb)
            names = [state[gi]["name"] for gi in cand]
            case |= dict(type=label, text=G[case["story"]]["text"], candidates=names,
                         target_in_candidates=case["target"] in names,
                         choice=prompts.kev_group_choice_question(v, [M.view(v, state[gi], emb) for gi in cand], case["kind"]),
                         old=[M.old_question(v, state[gi], case["kind"]) for gi in cand])
            out[gen].append(case)
    print(f"{r:28} failures {len(fails):4}  agreements {len(agrees):5} (sampled {min(N_AGREE, len(agrees))})  "
          f"failures with the target among the candidates: {sum(1 for c in out[gen] if c['run'] == r and c['type'] == 'failure' and c['target_in_candidates'])}")
for gen, cs in out.items():
    json.dump(cs, open(HERE / f"cases_{gen}.json", "w"))
    print(gen, len(cs), "cases")
