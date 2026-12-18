"""Section 2, Step 1 in choice form (see method_Oct.tex): the same grouping as merge_kev.py, with one choice question
per node instead of one question per (node, group) pair, so the questions per story no longer grow with the number of
groups.

  Candidates  for each node, the groups of the same kind closest to it: each group is scored by its most similar
              member (cosine similarity of sentence embeddings, ST_MODEL); the K_EVENT (events) or K_PARTICIPANT
              (participants) best are the candidates. With fewer groups than that, every group is a candidate.
  Question 1  "which of these groups is the node, or none?" (kev_group_choice.md), one option per candidate shown by
              its most frequent members, asked in two orders (closest first, and reversed; "none" last in both): a
              group's probability is the mean over the two orders.
  Question 2  events only: for the group the node is proposed to, the per-group question of merge_kev.py
              (kev_group.md: same / opposite / different) gives the sign; "different" sends the node to its next
              group.
  Assignment  as in merge_kev.py, a group takes at most one node per story and a node joins at most one group. In
              rounds: every unplaced node proposes its most probable untried group whose probability exceeds its
              "none"; when two nodes propose the same group, the more probable one is proposed and the other tries
              its next group in the next round. A node with no group left starts its own group. No node is dropped.
The state is saved after every story (<outdir>/grouping_state.json), so a run resumes where it stopped.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from . import prompts
from .kev_client import KevClient
from .merge_kev import abstraction

K_EVENT = int(os.environ.get("GROUP_K_EVENT", 20))
K_PARTICIPANT = int(os.environ.get("GROUP_K_PARTICIPANT", 5))
assert max(K_EVENT, K_PARTICIPANT) <= 25       # options are lettered A-Z in the LLM adapter: K groups + "none"


def choice_merge(kev: KevClient, graphs: list[dict], state_path: Path | None = None, log=print) -> dict:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(os.environ.get("ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2"), device="cpu")
    emb: dict[str, np.ndarray] = {}

    def embed(texts):
        new = [t for t in dict.fromkeys(texts) if t not in emb]
        if new:
            emb.update(zip(new, model.encode(new, normalize_embeddings=True, batch_size=256)))

    groups: list[dict] = []            # {"kind", "name", "members": [[j, v, sign]]}
    decisions: list[dict] = []         # every question 1 and question 2 and its answer
    done: list[str] = []
    if state_path and state_path.exists():
        st = json.loads(state_path.read_text())
        groups, decisions, done = st["groups"], st["decisions"], st["done"]
        log(f"resuming: {len(done)} of {len(graphs)} stories already grouped")
    embed([m[1] for G in groups for m in G["members"]])

    for g in graphs:
        j, kinds = g["id"], g.get("kinds") or {}
        if j in done:
            continue
        nodes = list(g["nodes"])
        embed(nodes)
        # question 1, both orders, for every node that has a group of its kind
        qs, keys, cand = {}, [], {}
        for v in nodes:
            k = kinds.get(v, "event")
            pool = [gi for gi, G in enumerate(groups) if G["kind"] == k]
            if not pool:
                continue
            score = {gi: max(float(emb[v] @ emb[m[1]]) for m in groups[gi]["members"]) for gi in pool}
            c = sorted(pool, key=lambda gi: -score[gi])[:K_PARTICIPANT if k == "participant" else K_EVENT]
            cand[v] = c
            shown = [[m[1] for m in groups[gi]["members"] if m[2] > 0] for gi in c]
            for o, order in (("a", list(range(len(c)))), ("b", list(range(len(c)))[::-1])):
                qs[f"q{len(keys)}"] = prompts.kev_group_choice_question(v, [shown[i] for i in order], k)
                keys.append((v, o, order))
        prob = {v: {gi: 0.0 for gi in c} | {"none": 0.0} for v, c in cand.items()}
        if qs:
            ans = kev.ask(g["text"], qs)
            for i, (v, o, order) in enumerate(keys):
                pr = ans[f"q{i}"]["probabilities"]
                for pos, ci in enumerate(order):
                    prob[v][cand[v][ci]] += pr.get(f"group {pos + 1}", 0.0) / 2
                prob[v]["none"] += pr.get("none", 0.0) / 2
            for v in cand:
                decisions.append({"narrative": j, "node": v, "question": "choice",
                                  "candidates": [groups[gi]["name"] for gi in cand[v]],
                                  "probs": {groups[gi]["name"]: round(prob[v][gi], 4) for gi in cand[v]} | {"none": round(prob[v]["none"], 4)}})
        # assignment in rounds, question 2 for events
        placed, taken, tried = {}, set(), {v: set() for v in cand}
        while True:
            prop = {}
            for v in cand:
                if v in placed:
                    continue
                opts = [gi for gi in cand[v] if gi not in taken and gi not in tried[v] and prob[v][gi] > prob[v]["none"]]
                if opts:
                    prop[v] = max(opts, key=lambda gi: prob[v][gi])
            if not prop:
                break
            win = {}
            for v, gi in sorted(prop.items(), key=lambda x: -prob[x[0]][x[1]]):
                if gi not in win.values():
                    win[v] = gi
            ev = [v for v in win if kinds.get(v, "event") == "event"]
            for v in win:
                if v not in ev:                    # participants: question 1 decides
                    placed[v] = (win[v], 1); taken.add(win[v])
            if ev:
                q2 = {f"s{i}": prompts.kev_group_question(v, [m[1] for m in groups[win[v]]["members"] if m[2] > 0], "event")
                      for i, v in enumerate(ev)}
                a2 = kev.ask(g["text"], q2)
                for i, v in enumerate(ev):
                    pr = a2[f"s{i}"]["probabilities"]; ch = max(pr, key=pr.get)
                    decisions.append({"narrative": j, "node": v, "question": "sign", "group": groups[win[v]]["name"],
                                      "probs": {r: round(x, 4) for r, x in pr.items()}, "choice": ch})
                    if ch in ("same", "opposite"):
                        placed[v] = (win[v], 1 if ch == "same" else -1); taken.add(win[v])
                    else:
                        tried[v].add(win[v])
        log(f"[{j}]")
        for v in nodes:
            if v in placed:
                gi, sign = placed[v]
                groups[gi]["members"].append([j, v, sign])
                log(f"  {v!r} -> {groups[gi]['name']!r}" + ("  (opposite)" if sign < 0 else ""))
            else:
                name = v if all(G["name"] != v for G in groups) else f"{v} ({j})"
                groups.append({"kind": kinds.get(v, "event"), "name": name, "members": [[j, v, 1]]})
                log(f"  {v!r} -> new group")
        done.append(j)
        if state_path:                             # saved after every story: a stopped run resumes here
            tmp = state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"groups": groups, "decisions": decisions, "done": done}))
            tmp.replace(state_path)

    out = abstraction(groups, graphs, decisions)
    out["ties"] = []
    out["grouping"] = {"form": "choice", "k_event": K_EVENT, "k_participant": K_PARTICIPANT,
                       "embedding": os.environ.get("ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2")}
    return out
