"""Asks the replay cases (make_cases.py) with the decision model at --kev-url: the choice question, then the old
question for the chosen group and, after "different", for the next group above "none" (at most merge_choice.MAX_TRIES),
as pipeline/merge_choice.py does. Writes results_<generator>.json and prints, per run and type (failure / agreement),
the share of cases now placed in the target group with the target sign.
Usage: python benchmark/choice_replay/run_cases.py cases_<gen>.json --kev-url URL [--workers 32]"""
import argparse, collections, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))
from pipeline.kev_client import KevClient                          # noqa: E402
from pipeline.merge_choice import MAX_TRIES                         # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("cases"); ap.add_argument("--kev-url", required=True)
ap.add_argument("--workers", type=int, default=32); a = ap.parse_args()
cases = json.load(open(a.cases))

def one(c):
    kev = KevClient(a.kev_url)
    pr = kev.ask(c["text"], {"q": c["choice"]})["q"]["probabilities"]
    p = {name: pr.get(f"group {i + 1}", 0.0) for i, name in enumerate(c["candidates"])}
    order = sorted((n for n in p if p[n] > pr.get("none", 0.0)), key=lambda n: -p[n])[:MAX_TRIES]
    asked, placed = [], ("new group", 1)
    for n in order:
        ans = kev.ask(c["text"], {"s": c["old"][c["candidates"].index(n)]})["s"]["probabilities"]
        ch = max(ans, key=ans.get); asked.append({"group": n, "choice": ch, "probs": ans})
        if ch in ("same", "opposite"):
            placed = (n, 1 if ch == "same" else -1); break
    r = {k: c[k] for k in ("run", "story", "node", "kind", "type", "target", "target_sign", "first_run", "first_run_sign", "target_in_candidates")}
    return r | {"choice_probs": p | {"none": pr.get("none", 0.0)}, "old_asked": asked, "placed": placed[0], "placed_sign": placed[1],
                "correct": placed == (c["target"], c["target_sign"])}

with ThreadPoolExecutor(a.workers) as ex:
    res = list(ex.map(one, cases))
json.dump(res, open(Path(a.cases).with_name(Path(a.cases).name.replace("cases_", "results_")), "w"), indent=1)
S = collections.defaultdict(lambda: [0, 0])
for r in res:
    for key in ((r["run"], r["type"]), (r["run"], r["type"] + (" (target among candidates)" if r["target_in_candidates"] else " (target NOT among candidates)"))):
        S[key][0] += r["correct"]; S[key][1] += 1
for (run, t), (k, n) in sorted(S.items()):
    print(f"{run:28} {t:42} now right: {k:4} of {n:4} ({k / n:.0%})")
