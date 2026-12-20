"""Section 2, Steps 1-2 (see method_Oct.tex): group nodes across narratives with Kev,
then align their direction. Replaces the Gemma merge (abstraction.py).

  Step 1  narratives are taken one at a time. Each node of the first narrative starts a
          group. For each later narrative, every node is compared with every existing
          group of the same kind in one Kev request: events get "same / opposite /
          different", participants "same / different". Assignment takes the most
          probable (node, group) pair first; a group takes at most one node per
          narrative and a node joins at most one group. A node with no "same" or
          "opposite" answer starts its own group. No node is dropped.
  Step 2  a node that joined as "opposite" gets sign -1: its value is flipped (Step 3)
          and its arrows flip enables <-> blocks (Step 5).
Naming (LLM, after Kev has grouped): each group gets a high-level concept name, events
by meaning and participants by role (name_groups.md); a group with opposite members also
gets the high-level name of its opposite meaning ("opposite_name"), shown on those
members' nodes. Until then a group is labelled by its first member.
"""

from __future__ import annotations

import json
import os

from . import prompts
from .kev_client import KevClient
from .llm_client import LLMClient
from .schema import NodeClustering


TIE = 0.01                             # answers within this of each other are a tie: the tie question decides (kev_merge)
# For large data (both off by default, which is the procedure above unchanged): GROUP_TOPK=k asks each node only about
# the k groups of its kind closest to it (each group scored by its most similar member, cosine similarity of sentence
# embeddings, ST_MODEL); GROUP_SHOW=n lists a group in the question by the n of its "same" members closest to the mean
# embedding of its "same" members, repeats kept, closest first (instead of all its "same" members in order).
TOPK = int(os.environ.get("GROUP_TOPK", 0))
SHOW = int(os.environ.get("GROUP_SHOW", 0))


def central_members(words: list[str], emb: dict, n: int) -> list[str]:
    """The n members closest to the mean embedding of all of them (repeats count and are kept), closest first; members
    equally close keep their order in the group."""
    import numpy as np
    if not words:
        return []
    c = np.mean([emb[w] for w in words], 0)
    return sorted(words, key=lambda w: -float(emb[w] @ c))[:n]


def kev_merge(kev: KevClient, graphs: list[dict], log=print, state_path=None) -> dict:
    groups: list[dict] = []            # {"kind", "name", "members": [[j, v, sign]]}
    decisions: list[dict] = []
    ties: list[dict] = []              # every tie question and its answer
    done: list[str] = []
    if state_path and state_path.exists():                  # resume: the state is saved after every story
        st = json.loads(state_path.read_text())
        groups, decisions, ties, done = st["groups"], st["decisions"], st["ties"], st["done"]
        log(f"resuming: {len(done)} of {len(graphs)} stories already grouped")
    emb = {}
    if TOPK or SHOW:
        from .merge_choice import embed, load_model
        model = load_model()
        embed(model, emb, [m[1] for G in groups for m in G["members"]])
    for g in graphs:
        j, kinds = g["id"], g.get("kinds") or {}
        if j in done:
            continue
        nodes = list(g["nodes"])
        if emb or TOPK or SHOW:
            embed(model, emb, nodes)
        qs, keys = {}, []
        for v in nodes:
            k = kinds.get(v, "event")
            pool = [gi for gi, G in enumerate(groups) if G["kind"] == k]
            if TOPK:                       # only the TOPK groups closest to v
                score = {gi: max(float(emb[v] @ emb[m[1]]) for m in groups[gi]["members"]) for gi in pool}
                pool = sorted(pool, key=lambda gi: -score[gi])[:TOPK]
            for gi in pool:
                G = groups[gi]
                shown = [m[1] for m in G["members"] if m[2] > 0]
                if SHOW:                   # its SHOW "same" members closest to their mean, repeats kept
                    shown = central_members(shown, emb, SHOW)
                others = [o for o in nodes if o != v and kinds.get(o, "event") == k]    # the story's other nodes of its kind
                qs[f"q{len(keys)}"] = prompts.kev_group_question(v, shown, k, others)
                keys.append((v, gi))
        cands = []
        if qs:
            ans = kev.ask(g["text"], qs)
            for i, (v, gi) in enumerate(keys):
                pr = ans[f"q{i}"]["probabilities"]
                choice = max(pr, key=pr.get)
                decisions.append({"narrative": j, "node": v, "group": groups[gi]["name"],
                                  "probs": {r: round(x, 4) for r, x in pr.items()}, "choice": choice})
                if choice in ("same", "opposite"):
                    cands.append((pr[choice], v, gi, 1 if choice == "same" else -1))
        # a node "same"/"opposite" to several groups with probabilities within TIE of its best one is a tie: the
        # same model is asked which of those groups the node is (kev_group_tie.md), in both group orders; the means
        # order the tied groups for this node (the tie's winner first). The tied groups are kept: if the winner is
        # taken by another node of this story, the node goes to the next tied group (was: the other tied groups were
        # dropped, and a node whose winner was taken started a new group although it fitted the others). A group the
        # node answered "opposite" to is shown as "the opposite of the events like ...".
        best, rank = {}, {}                      # rank: (node, group) -> place in the tie's order (0 = winner)
        for p, v, gi, sign in cands:
            best[v] = max(best.get(v, 0.0), p)
        for v in list(best):
            tied = [gi for p, w, gi, s in cands if w == v and best[v] - p <= TIE]
            if len(tied) < 2:
                continue
            shown = [[m[1] for m in groups[gi]["members"] if m[2] > 0] for gi in tied]
            signs = [next(s for p, w, g2, s in cands if w == v and g2 == gi) for gi in tied]   # -1: joins as its opposite
            kv = kinds.get(v, "event")                # participants: the participant wording of the tie question
            q1 = prompts.kev_group_tie_question(v, shown, signs, kv)
            q2 = prompts.kev_group_tie_question(v, shown[::-1], signs[::-1], kv)
            a = kev.ask(g["text"], {"t1": q1, "t2": q2})
            p1 = [a["t1"]["probabilities"][f"group {i + 1}"] for i in range(len(tied))]
            p2 = [a["t2"]["probabilities"][f"group {len(tied) - i}"] for i in range(len(tied))]
            mean = [(x + y) / 2 for x, y in zip(p1, p2)]
            order = sorted(range(len(tied)), key=lambda i: -mean[i])
            win = tied[order[0]]
            ties.append({"narrative": j, "node": v, "groups": [groups[gi]["name"] for gi in tied],
                         "probs": [round(x, 4) for x in mean], "choice": groups[win]["name"],
                         "order": [groups[tied[i]]["name"] for i in order]})
            for r, i in enumerate(order):
                rank[(v, tied[i])] = r
            cands = [(best[c[1]] if (c[1], c[2]) in rank else c[0],) + c[1:] for c in cands]   # tied groups: one level
        placed, taken = {}, set()
        for p, v, gi, sign in sorted(cands, key=lambda c: (-c[0], rank.get((c[1], c[2]), 0))):
            if v in placed or gi in taken:
                continue
            placed[v] = (gi, sign)
            taken.add(gi)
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
        if state_path:                     # saved after every story: a stopped run resumes here
            tmp = state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"groups": groups, "decisions": decisions, "ties": ties, "done": done}))
            tmp.replace(state_path)

    out = abstraction(groups, graphs, decisions)
    out["ties"] = ties
    if TOPK or SHOW:
        out["grouping"] = {"topk": TOPK, "show": SHOW, "embedding": os.environ.get("ST_MODEL", "sentence-transformers/all-MiniLM-L6-v2")}
    return out


def abstraction(groups: list[dict], graphs: list[dict], decisions: list[dict]) -> dict:
    """The grouping as abstraction.json: concepts with their members [story, node, sign], the story x concept
    table and every story's arrows between concepts (an opposite member flips enables <-> blocks)."""
    concepts = {G["name"]: {"kind": G["kind"], "members": G["members"]} for G in groups}
    narratives = [g["id"] for g in graphs]
    table = {j: {c: (1 if any(m[0] == j for m in d["members"]) else None) for c, d in concepts.items()}
             for j in narratives}
    of = {(m[0], m[1]): (c, m[2]) for c, d in concepts.items() for m in d["members"]}
    flip = {"enables": "blocks", "blocks": "enables"}
    concept_edges = {}
    for g in graphs:
        j, es = g["id"], []
        for e in g["edges"]:
            (ch, sh), (ct, st) = of[(j, e["head"])], of[(j, e["tail"])]
            rel = e["rel"] if sh * st > 0 else flip.get(e["rel"], e["rel"])
            es.append({"head": ch, "tail": ct, "rel": rel, "prob": e["prob"]})
        concept_edges[j] = es
    return {"concepts": concepts, "dropped": [], "table": table,
            "concept_edges": concept_edges, "decisions": decisions}


def name_groups(client: LLMClient, abst: dict, log=print) -> dict:
    """High-level names for Kev's groups, one LLM call per kind. Renames the concepts in
    abst (concepts, table, concept_edges); the grouping itself is unchanged."""
    rename: dict[str, str] = {}
    for kind in ("event", "participant"):
        names = [c for c, d in abst["concepts"].items() if d["kind"] == kind]
        if not names:
            continue
        lines = []
        for i, c in enumerate(names):
            ms = "; ".join(f'"{m[1]}"' + (" (opposite)" if m[2] < 0 else "") for m in abst["concepts"][c]["members"])
            lines.append(f"  g{i}: {ms}")
        try:
            out = client.complete(task="name_groups", schema=NodeClustering, temperature=0.0,
                                  prompt=prompts.name_groups_prompt(kind, "\n".join(lines)))
            mapping = {k.strip(): v.strip() for k, v in out.mapping.items()}
        except Exception as e:
            log(f"  naming failed ({type(e).__name__}: {e}); groups keep their labels")
            mapping = {}
        used = set(rename.values())
        for i, c in enumerate(names):
            new = mapping.get(f"g{i}") or c
            opp_name = mapping.get(f"g{i}-opposite")
            if opp_name and any(m[2] < 0 for m in abst["concepts"][c]["members"]):
                abst["concepts"][c]["opposite_name"] = opp_name   # shown on opposite members' nodes
            base, n = new, 2
            while new in used:                      # different groups keep different names
                new, n = f"{base} ({n})", n + 1
            used.add(new)
            rename[c] = new
            log(f"  [{kind}] {new}" + (f" / opposite: {abst['concepts'][c]['opposite_name']}"
                                       if "opposite_name" in abst["concepts"][c] else "")
                + "  <-  " + "; ".join(m[1] for m in abst["concepts"][c]["members"]))
    abst["concepts"] = {rename[c]: d for c, d in abst["concepts"].items()}
    abst["table"] = {j: {rename[c]: v for c, v in row.items()} for j, row in abst["table"].items()}
    abst["concept_edges"] = {j: [{**e, "head": rename[e["head"]], "tail": rename[e["tail"]]} for e in es]
                             for j, es in abst["concept_edges"].items()}
    abst["labels"] = {new: old for old, new in rename.items()}
    return abst
