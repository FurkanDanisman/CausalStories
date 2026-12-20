"""Test of the grouping question with the story's other events (prompt_templates/kev_group_ctx.md). From a finished
grouping (grouping_state.json), every story where two or more EVENT nodes answered "same" or "opposite" to the same
group (the case that made duplicate groups) is asked again, for each of those nodes, with the group as it stood before
that story (its 20 central "same" members, as GROUP_SHOW=20 lists it):
  A  the original question (kev_group.md)                       - should reproduce the recorded answers
  B  the question with the other events and "if one of them fits this group better than <node>, it is a different event"
Per pair of claiming nodes: exactly one "same/opposite" (the goal), both (no change), none (both dropped out).
Writes results.json next to this file. Usage (job with the decision model served, KEV_MODEL=llm:llm):
  python benchmark/group_ctx_test/run.py <run dir> --kev-url URL [--max 200]"""
import argparse, collections, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; PIPE = HERE.parent.parent
sys.path.insert(0, str(PIPE))
from pipeline import prompts, merge_choice as M                       # noqa: E402
from pipeline.merge_kev import central_members                         # noqa: E402
from pipeline.kev_client import KevClient                              # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--kev-url", required=True); ap.add_argument("--max", type=int, default=200)
a = ap.parse_args(); R = Path(a.run)
s = json.load(open(R / "grouping_state.json")); order = s["done"]; pos = {j: i for i, j in enumerate(order)}
G = {g["name"]: g for g in s["groups"]}
story = {j: json.load(open(R / f"{j}__gemma-kev.chain.json")) for j in order}
claims = collections.defaultdict(list)                                  # (story, group) -> nodes that said same / opposite
for d in s["decisions"]:
    if d["choice"] in ("same", "opposite"):
        claims[(d["narrative"], d["group"])].append((d["node"], d["choice"], d["probs"]))
model = M.load_model(); emb = {}
pairs = []
for (j, g), cl in claims.items():
    ev = [c for c in cl if (story[j].get("kinds") or {}).get(c[0], "event") == "event"]
    if len(ev) < 2 or g not in G: continue
    same = [m[1] for m in G[g]["members"] if pos[m[0]] < pos[j] and m[2] > 0]
    if not same: continue
    M.embed(model, emb, same)
    shown = central_members(same, emb, 20)
    events = [n for n in story[j]["nodes"] if (story[j].get("kinds") or {}).get(n, "event") == "event"]
    pairs.append({"story": j, "group": g, "shown": shown, "text": story[j]["text"],
                  "nodes": [{"node": v, "recorded": ch, "recorded_probs": pr, "others": [e for e in events if e != v]} for v, ch, pr in ev]})
pairs = pairs[:a.max]
print(len(pairs), "stories x group with two or more claiming event nodes", flush=True)

def q_ctx(v, shown, others):
    listing = "\n".join(f'  - "{m}"' for m in shown)
    return {"type": "choice", "criteria": prompts.KEV_GROUP_OPTIONS,
            "instructions": prompts.render("kev_group_ctx.md", NODE=v, MEMBERS=listing, OTHER_EVENTS=", ".join(f'"{o}"' for o in others))}

def one(p):
    kev = KevClient(a.kev_url); qs = {}
    for i, n in enumerate(p["nodes"]):
        qs[f"a{i}"] = prompts.kev_group_question(n["node"], p["shown"], "event")
        qs[f"b{i}"] = q_ctx(n["node"], p["shown"], n["others"])
    ans = kev.ask(p["text"], qs)
    for i, n in enumerate(p["nodes"]):
        for k in "ab":
            pr = ans[f"{k}{i}"]["probabilities"]; n[k] = max(pr, key=pr.get); n[k + "_probs"] = pr
    return {k: v for k, v in p.items() if k != "text"}

with ThreadPoolExecutor(16) as ex:
    res = list(ex.map(one, pairs))
json.dump(res, open(HERE / f"results_{R.name}.json", "w"), indent=1)
joins = lambda x: x in ("same", "opposite")
for k, lab in (("a", "A original question"), ("b", "B with the other events")):
    C = collections.Counter()
    for p in res:
        n = sum(joins(x[k]) for x in p["nodes"]); C["exactly one joins" if n == 1 else "none joins" if n == 0 else "two or more join"] += 1
    print(f"{lab:26} {dict(C)}")
rep = sum(x["a"] == x["recorded"] for p in res for x in p["nodes"]); tot = sum(len(p["nodes"]) for p in res)
print(f"A reproduces the recorded answer: {rep}/{tot}")
print("examples (B):")
for p in res[:12]:
    print(f"  {p['story']} group {p['group']!r}: " + "; ".join(f"{x['node']!r} A={x['a']} B={x['b']}" for x in p["nodes"]))
