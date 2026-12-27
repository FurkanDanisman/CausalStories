"""Exploratory (Furkan, 2026-12-24): the second Claude-agent ASRS run (agent_run_v2.py) with implied events weighted
by the implied step's own probability. Not the method: the pipeline code and method_Oct.tex are unchanged.

Weight of a concept in a report: 1 if the report names it (and for the NASA outcome and participants); otherwise the
probability of the implied answer that was chosen (happened or did not happen).
  arrows (combine step)   each report's answer for a pair counts with the product of the two concepts' weights;
  number on an arrow      P(tail = 1 | head = 1): each report counts with the product of the two weights;
  CPTs (Step 8)           each report counts with the product of the weights of the node and its parents;
  usage                   a report with an implied value counts as its weight;
  cycle step, shortcut check   unweighted (the Wilcoxon and Fisher tests take one unweighted answer per report).
A pair the agent did not write down is none 0.95, the rest split evenly (the bound the agents' instruction gives).

  python benchmark/asrs/agent_run_v2_weighted.py build
  python benchmark/asrs/agent_run_v2_weighted.py plot 0.10 <plot script>"""
import json, os, sys, runpy
from pathlib import Path
HERE = Path(__file__).parent; PIPE = HERE.parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(PIPE))
import agent_run_v2 as v2                                                       # noqa: E402
from pipeline import matrix                                                    # noqa: E402
ar = v2.ar
ar.OUT = PIPE / "grid_asrs_crew" / "asrs_crew_ifr__agents_v2_weighted"
v2.SILENT = {"enables": 0.025, "blocks": 0.025, "none": 0.95}
v2.TWO_OUTCOMES = True
ANS = matrix.ANSWERS
_W = {}


def weights():
    """{report: {concept: weight}} for implied values only; everything else is 1."""
    if not _W:
        for j, d in json.load(open(ar.OUT / "implied.json")).items():
            _W[j] = {c: max(tr) for c, tr in (d.get("implied_probabilities") or {}).items()
                     if isinstance(tr, list) and len(tr) == 3 and max(range(3), key=lambda i: tr[i]) < 2}
    return _W


def w(j, c):
    return weights().get(j, {}).get(c, 1.0)


_WA = {}


def wa(j, c):
    """Weight at the combine step. As w, except where a build keeps an agent's implied probability for arrows only."""
    if not _WA:
        _WA["_"] = {}
        for jj, d in json.load(open(ar.OUT / "implied.json")).items():
            _WA[jj] = {cc: max(tr) for cc, tr in (d.get("arrow_only_probabilities") or {}).items()
                       if isinstance(tr, list) and len(tr) == 3 and max(range(3), key=lambda i: tr[i]) < 2}
    return _WA.get(j, {}).get(c, w(j, c))


class P(dict):                                    # one report's answer, carrying its report id
    pass


_cells = matrix.cells


def move_blocks(out):
    """Furkan, 2026-12-24: a pair whose combined answer into 'Airborne conflict' is "blocks" (an event that resolves
    the conflict) is about how the conflict ended: all its answers are moved, as they are, onto the outcome box
    'Less severe conflict'. Pairs whose combined answer is enables or none stay on 'Airborne conflict'."""
    AC = v2.ar.concepts()[3]["E_CONFLICT"]
    for c in out.values():
        for (x, y) in [k for k in c if k[1] == AC and k[0] != AC]:
            items = c[(x, y)]
            ws = [w(j, x) * w(j, y) for j, _ in items]; tot = sum(ws)
            m = {r: sum(wi * pr[r] for wi, (_, pr) in zip(ws, items)) / tot for r in ANS}
            if max(m, key=m.get) == "blocks":
                c.setdefault((x, v2.LESS), []).extend(c.pop((x, y)))
    return out


def cells(outdir, abst, graphs, ids=False):
    out = _cells(outdir, abst, graphs, ids=True)
    if v2.TWO_OUTCOMES and v2.LESS_BOX:
        out = move_blocks(out)
    if ids:
        return out
    res = {}
    for view, c in out.items():
        res[view] = {}
        for key, items in c.items():
            lst = []
            for j, pr in items:
                p = P(pr); p.j = j; lst.append(p)
            res[view][key] = lst
    return res


def arrows(cell):
    res = []
    for (x, y), prs in cell.items():
        if x == y:
            continue
        ws = [wa(p.j, x) * wa(p.j, y) for p in prs]; tot = sum(ws)
        m = {r: sum(wi * p[r] for wi, p in zip(ws, prs)) / tot for r in ANS}
        top = max(m, key=m.get)
        if top != "none":
            mm = matrix.meta([[p[top]] for p in prs])                         # estimate and interval: unweighted, as before
            res.append({"head": x, "tail": y, "rel": top, "average": round(m[top], 4), "estimate": mm["estimate"],
                        "ci95": mm["ci95"] if len(prs) > 1 else None, "n": len(prs), "weight": round(tot, 2)})
    return res


def cond_prob(table, x, y):
    k = n = 0.0
    for j, v in table.items():
        if v.get(x) == 1 and v.get(y) is not None:
            ww = w(j, x) * w(j, y); n += ww; k += ww * (v[y] == 1)
    return round(k, 3), round(n, 3)


def usage_from(abst, imp, ids):
    n, keep, out = len(ids) or 1, set(ids), {}
    for c, d in abst["concepts"].items():
        named = {m[0] for m in d["members"]} & keep
        u = float(len(named))
        if d["kind"] == "event":
            u += sum(w(j, c) for j in keep - named if (imp.get(j) or {}).get("values", {}).get(c) in (0, 1))
        out[c] = u / n
    return out


def model(arrows_, table, keep=None):
    arr = [a for a in arrows_ if keep is None or (a["head"] in keep and a["tail"] in keep)]
    nodes = sorted({x for a in arr for x in (a["head"], a["tail"])})
    parents, removed = {c: [] for c in nodes}, []

    def reaches(u, v):
        stack, seen = [u], set()
        while stack:
            x = stack.pop()
            if x == v:
                return True
            if x in seen:
                continue
            seen.add(x)
            stack += [c for c in nodes if x in parents[c]]
        return False
    for a in sorted(arr, key=lambda a: -a["estimate"]):
        if reaches(a["tail"], a["head"]):
            removed.append([a["head"], a["tail"]])
        else:
            parents[a["tail"]].append(a["head"])
    p, cnt, marg = {}, {}, {}
    for c in nodes:
        known = [(j, r) for j, r in table.items() if r.get(c) is not None]
        tw = sum(w(j, c) for j, _ in known)
        marg[c] = sum(w(j, c) * (r[c] == 1) for j, r in known) / tw if tw else 0.0
        tally = {}
        for j, r in known:
            if all(r.get(q) in (0, 1) for q in parents[c]):
                key = "".join(str(r[q]) for q in parents[c]); ww = w(j, c)
                for q in parents[c]:
                    ww *= w(j, q)
                k, n = tally.get(key, (0.0, 0.0))
                tally[key] = (k + ww * (r[c] == 1), n + ww)
        p[c] = {key: k / n for key, (k, n) in tally.items() if n}
        cnt[c] = {key: round(n, 3) for key, (k, n) in tally.items()}
    return {"parents": parents, "p": p, "n": cnt, "marginal": marg, "removed": removed}


matrix.cells, matrix.arrows, matrix.cond_prob, matrix.usage_from, matrix.model = cells, arrows, cond_prob, usage_from, model

if __name__ == "__main__":
    if sys.argv[1] == "build":
        v2.build()
    else:                                          # plot <cut> <plot script>: the plot script, with the weighted functions
        cut, script = sys.argv[2], sys.argv[3]
        sys.argv = [script, f"--cut={cut}"]
        runpy.run_path(script, run_name="__main__")
