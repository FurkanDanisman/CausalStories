"""Section 2, Step 1 in choice form (see method_Oct.tex): the grouping of merge_kev.py, with the per-group question
asked only for the groups a choice question picks, so the questions per story no longer grow with the number of
groups.

  Candidates  for each node, the groups of the same kind closest to it: each group is scored by its most similar
              member (cosine similarity of sentence embeddings, ST_MODEL); the K_EVENT (events) or K_PARTICIPANT
              (participants) best are the candidates. With fewer groups than that, every group is a candidate.
  Choice      "which group is the node the same event as, or the opposite of, or none?" (kev_group_choice.md: the
              text of kev_group.md; participants kev_group_choice_participant.md), asked once, closest group first.
              Each option shows a group by its 10 most representative "same" wordings (closest to the mean embedding
              of its "same" members) plus the member closest to the node, and its 10 most representative opposite
              wordings as "stated the other way round".
  Old question  for the chosen group, merge_kev.py's question unchanged (kev_group.md: same / opposite / different;
              participants kev_group_participant.md: same / different). As there, "same" or "opposite" joins the
              group (opposite: sign -1) and "different" means not this group: the old question is then asked for the
              node's next most probable group from the choice, at most MAX_TRIES groups, only groups more probable
              than "none".
  Assignment  as in merge_kev.py, a group takes at most one node per story and a node joins at most one group: in
              rounds, every unplaced node proposes its next group; when two nodes propose the same group, the more
              probable one is asked first and the other proposes again in the next round. A node with no group left
              starts its own group. No node is dropped.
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
SHOW = 10                                      # representative wordings per side of a group
MAX_TRIES = 5                                  # old questions per node at most
assert max(K_EVENT, K_PARTICIPANT) <= 25       # options are lettered A-Z in the LLM adapter: K groups + "none"


def load_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(os.environ.get("ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2"), device="cpu")


def embed(model, emb: dict, texts) -> None:
    new = [t for t in dict.fromkeys(texts) if t not in emb]
    if new:
        emb.update(zip(new, model.encode(new, normalize_embeddings=True, batch_size=256)))


def representative(words: list[str], emb: dict, n: int = SHOW) -> list[str]:
    """The n distinct wordings closest to the mean embedding of all the words (repeats count in the mean)."""
    if not words:
        return []
    c = np.mean([emb[w] for w in words], 0)
    return sorted(dict.fromkeys(words), key=lambda w: -float(emb[w] @ c))[:n]


def candidates(v: str, kind: str, groups: list[dict], emb: dict) -> list[int]:
    """Indices of the groups of this kind closest to node v (by each group's most similar member), closest first."""
    pool = [gi for gi, G in enumerate(groups) if G["kind"] == kind]
    score = {gi: max(float(emb[v] @ emb[m[1]]) for m in groups[gi]["members"]) for gi in pool}
    return sorted(pool, key=lambda gi: -score[gi])[:K_PARTICIPANT if kind == "participant" else K_EVENT]


def view(v: str, G: dict, emb: dict) -> tuple[list[str], list[str]]:
    """A group as shown in the choice: representative "same" and opposite wordings, plus the member closest to v."""
    same = [m[1] for m in G["members"] if m[2] > 0]
    opp = [m[1] for m in G["members"] if m[2] < 0]
    s, o = representative(same, emb), representative(opp, emb)
    near = max(G["members"], key=lambda m: float(emb[v] @ emb[m[1]]))
    if near[2] > 0 and near[1] not in s:
        s.append(near[1])
    if near[2] < 0 and near[1] not in o:
        o.append(near[1])
    return s, o


def old_question(v: str, G: dict, kind: str) -> dict:
    """merge_kev.py's per-group question, unchanged: the group's "same" members, all of them."""
    return prompts.kev_group_question(v, [m[1] for m in G["members"] if m[2] > 0], kind)


def choice_merge(kev: KevClient, graphs: list[dict], state_path: Path | None = None, log=print) -> dict:
    model = load_model()
    emb: dict[str, np.ndarray] = {}
    groups: list[dict] = []            # {"kind", "name", "members": [[j, v, sign]]}
    decisions: list[dict] = []         # every choice and old question and its answer
    done: list[str] = []
    if state_path and state_path.exists():
        st = json.loads(state_path.read_text())
        groups, decisions, done = st["groups"], st["decisions"], st["done"]
        log(f"resuming: {len(done)} of {len(graphs)} stories already grouped")
    embed(model, emb, [m[1] for G in groups for m in G["members"]])

    for g in graphs:
        j, kinds = g["id"], g.get("kinds") or {}
        if j in done:
            continue
        nodes = list(g["nodes"])
        embed(model, emb, nodes)
        kind = lambda v: kinds.get(v, "event")
        # the choice question, once per node that has a group of its kind, closest group first
        cand = {v: c for v in nodes if (c := candidates(v, kind(v), groups, emb))}
        qs = {f"q{i}": prompts.kev_group_choice_question(v, [view(v, groups[gi], emb) for gi in cand[v]], kind(v))
              for i, v in enumerate(cand)}
        prob = {}
        if qs:
            ans = kev.ask(g["text"], qs)
            for i, v in enumerate(cand):
                pr = ans[f"q{i}"]["probabilities"]
                prob[v] = {gi: pr.get(f"group {p + 1}", 0.0) for p, gi in enumerate(cand[v])} | {"none": pr.get("none", 0.0)}
                decisions.append({"narrative": j, "node": v, "question": "choice",
                                  "candidates": [groups[gi]["name"] for gi in cand[v]],
                                  "probs": {groups[gi]["name"]: round(prob[v][gi], 4) for gi in cand[v]} | {"none": round(prob[v]["none"], 4)}})
        # the old question for the chosen group; after "different" the next group (at most MAX_TRIES)
        placed, taken, tried = {}, set(), {v: [] for v in cand}
        while True:
            prop = {}
            for v in cand:
                if v in placed or len(tried[v]) >= MAX_TRIES:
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
            a2 = kev.ask(g["text"], {f"s{i}": old_question(v, groups[gi], kind(v)) for i, (v, gi) in enumerate(win.items())})
            for i, (v, gi) in enumerate(win.items()):
                pr = a2[f"s{i}"]["probabilities"]; ch = max(pr, key=pr.get)
                decisions.append({"narrative": j, "node": v, "question": "old", "group": groups[gi]["name"],
                                  "probs": {r: round(x, 4) for r, x in pr.items()}, "choice": ch})
                tried[v].append(gi)
                if ch in ("same", "opposite"):
                    placed[v] = (gi, 1 if ch == "same" else -1); taken.add(gi)
        log(f"[{j}]")
        for v in nodes:
            if v in placed:
                gi, sign = placed[v]
                groups[gi]["members"].append([j, v, sign])
                log(f"  {v!r} -> {groups[gi]['name']!r}" + ("  (opposite)" if sign < 0 else ""))
            else:
                name = v if all(G["name"] != v for G in groups) else f"{v} ({j})"
                groups.append({"kind": kind(v), "name": name, "members": [[j, v, 1]]})
                log(f"  {v!r} -> new group")
        done.append(j)
        if state_path:                             # saved after every story: a stopped run resumes here
            tmp = state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"groups": groups, "decisions": decisions, "done": done}))
            tmp.replace(state_path)

    out = abstraction(groups, graphs, decisions)
    out["ties"] = []
    out["grouping"] = {"form": "choice", "k_event": K_EVENT, "k_participant": K_PARTICIPANT, "show": SHOW,
                       "max_tries": MAX_TRIES, "embedding": os.environ.get("ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2")}
    return out
