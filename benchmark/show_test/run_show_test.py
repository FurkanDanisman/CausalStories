"""Why does Gemma split participants in grid_topk? For every participant node that started its own group (after the
first story) in the Gemma runs of grid_topk, every group it was asked about is asked again, same story, same question
(kev_group_participant.md), with the group listed three ways:
  A  the original list: all "same" members before that story, in the order they joined (as merge_kev did originally)
  B  the 20 "same" members closest to their mean embedding, repeats kept, closest first (merge_kev.central_members)
  C  what grid_topk sent: the 10 distinct wordings closest to the mean (checks the replay reproduces the run's answers)
Writes benchmark/show_test/results.json and prints, per run, how often each list gets "same".
Usage (in a job with the generator served, KEV_MODEL=llm:llm): python benchmark/show_test/run_show_test.py --kev-url URL"""
import argparse, collections, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; PIPE = HERE.parent.parent
sys.path.insert(0, str(PIPE))
from pipeline import prompts, merge_choice as M                    # noqa: E402
from pipeline.merge_kev import central_members                      # noqa: E402
from pipeline.kev_client import KevClient                           # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--kev-url", required=True); ap.add_argument("--grid", default="grid_topk")
a = ap.parse_args()
model = M.load_model(); emb = {}
cases = []
for w in ("addiction", "mental_health", "eyewitness"):
    R = PIPE / a.grid / f"{w}__gemma__llm"
    s = json.load(open(R / "grouping_state.json")); order = s["done"]; pos = {j: i for i, j in enumerate(order)}
    text = {j: json.load(open(R / f"{j}__gemma-kev.chain.json"))["text"] for j in order}
    byname = {g["name"]: g for g in s["groups"]}
    dec = collections.defaultdict(list)
    for d in s["decisions"]: dec[(d["narrative"], d["node"])].append(d)
    M.embed(model, emb, [m[1] for g in s["groups"] for m in g["members"]])
    for g in s["groups"]:
        if g["kind"] != "participant": continue
        j, v, _ = g["members"][0]
        if pos[j] == 0: continue
        for d in dec[(j, v)]:
            G = byname[d["group"]]
            same = [m[1] for m in sorted(G["members"], key=lambda m: pos[m[0]]) if pos[m[0]] < pos[j] and m[2] > 0]
            if not same: continue
            cases.append({"run": w, "story": j, "node": v, "group": d["group"], "recorded_same": d["probs"].get("same", 0.0),
                          "text": text[j], "A": same, "B": central_members(same, emb, 20), "C": M.representative(same, emb, 10)})
print(len(cases), "questions x 3 lists", flush=True)

def one(c):
    kev = KevClient(a.kev_url)
    ans = kev.ask(c["text"], {k: prompts.kev_group_question(c["node"], c[k], "participant") for k in "ABC"})
    return {k: v for k, v in c.items() if k != "text"} | {f"same_{k}": ans[k]["probabilities"].get("same", 0.0) for k in "ABC"}
with ThreadPoolExecutor(32) as ex:
    res = list(ex.map(one, cases))
json.dump(res, open(HERE / "results.json", "w"), indent=1)
for w in ("addiction", "mental_health", "eyewitness"):
    r = [x for x in res if x["run"] == w]
    if not r: continue
    n = len(r); f = lambda k: sum(x[f"same_{k}"] > 0.5 for x in r)
    rep = sum(abs(x["same_C"] - x["recorded_same"]) < 0.1 for x in r)
    print(f"{w:14} {n:5} questions | 'same' with A (original list) {f('A'):4} | B (20 central, repeats) {f('B'):4} | "
          f"C (as sent) {f('C'):4} | C reproduces the run's answer: {rep}/{n}")
    for x in [x for x in r if x["same_A"] > 0.5][:4]:
        print(f"    e.g. {x['story']} {x['node']!r} vs {x['group']!r}: A {x['same_A']:.2f}  B {x['same_B']:.2f}  C {x['same_C']:.2f} | B list: {x['B'][:8]}")
