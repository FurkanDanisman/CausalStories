"""Interventional effects in the world graph of a run (no model calls). The world graph at a usage cut is built as in
the plots (plot_gd3_world_graphs.world_graph: Step 5 cut, Step 7 cycle resolution, shortcut check); the causal model is
matrix.model over its arrows: P(node = 1 | parents), counted from the story table (Step 8). For every concept X and
every concept Y that X reaches by a directed path, the truncated factorization (Theorem 3) gives
  effect = P(Y = 1 | do(X = 1)) - P(Y = 1 | do(X = 0)),
computed exactly by summing over the ancestors of Y (forward pass over the graph in topological order, keeping the
joint of the nodes still needed). A parent setting that never occurs in the stories leaves the effect unidentified
(positivity, (I4)); such pairs are reported as such, never filled in. Next to it, the observed difference
P(Y = 1 | X = 1) - P(Y = 1 | X = 0) over the stories where both are known.
Usage: python benchmark/asrs/interventions.py <run dir> <cut> [out.tsv]"""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; PIPE = HERE.parent.parent
sys.path.insert(0, str(PIPE))
from pipeline import matrix                                                    # noqa: E402
ns = {"__file__": str(HERE.parent / "plot_gd3_world_graphs.py")}
exec(open(HERE.parent / "plot_gd3_world_graphs.py").read().split("SUPPORT = ")[0], ns)

RUN, CUT = Path(sys.argv[1]), float(sys.argv[2])
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else None
ns["CUT"] = CUT
kept, kind, usage, arr, knots, n = ns["world_graph"](RUN)
T = json.load(open(RUN / "network.json"))["table"]
M = matrix.model(arr, T, keep=kept)
par, P = M["parents"], M["p"]
nodes = list(par)
order, seen = [], set()
def visit(c):
    if c in seen: return
    seen.add(c); [visit(q) for q in par[c]]; order.append(c)
[visit(c) for c in nodes]
children = {c: [d for d in nodes if c in par[d]] for c in nodes}
def desc(x):
    out, st = set(), [x]
    while st:
        u = st.pop()
        for v in children[u]:
            if v not in out: out.add(v); st.append(v)
    return out
def anc(y):
    out, st = set(), [y]
    while st:
        u = st.pop()
        for q in par[u]:
            if q not in out: out.add(q); st.append(q)
    return out

class Unidentified(Exception):
    pass

def p_do(y, x, xv):
    """P(y = 1 | do(x = xv)), exact over the ancestors of y; Unidentified if a needed parent setting never occurs."""
    need = (anc(y) | {y})
    dist = {(): 1.0}; names = []
    for c in order:
        if c not in need: continue
        new = {}
        for assign, pr in dist.items():
            a = dict(zip(names, assign))
            if c == x:
                outs = [(xv, 1.0)]
            else:
                key = "".join(str(a[q]) for q in par[c])
                if key not in P[c]:
                    if pr > 1e-9: raise Unidentified(c)
                    continue
                q1 = P[c][key]; outs = [(1, q1), (0, 1 - q1)]
            for v, q in outs:
                if q > 0: new[assign + (v,)] = new.get(assign + (v,), 0) + pr * q
        names.append(c); dist = new
        # drop nodes no longer needed by any later node (keeps the joint small)
        later = [d for d in order[order.index(c) + 1:] if d in need]
        keepn = [nm for nm in names if nm == y or any(nm in par[d] for d in later)]
        if len(keepn) < len(names):
            idx = [names.index(nm) for nm in keepn]; red = {}
            for assign, pr in dist.items():
                k = tuple(assign[i] for i in idx); red[k] = red.get(k, 0) + pr
            dist, names = red, keepn
    i = names.index(y)
    return sum(pr for assign, pr in dist.items() if assign[i] == 1)

def observed(x, y):
    r = [v for v in T.values() if v.get(x) in (0, 1) and v.get(y) in (0, 1)]
    a = [v[y] for v in r if v[x] == 1]; b = [v[y] for v in r if v[x] == 0]
    if not a or not b: return None, len(a), len(b)
    return sum(a) / len(a) - sum(b) / len(b), len(a), len(b)

rows = []
for x in nodes:
    for y in desc(x):
        try:
            e = p_do(y, x, 1) - p_do(y, x, 0); why = ""
        except Unidentified as u:
            e, why = None, f"unidentified (no stories for a parent setting of {u.args[0]!r})"
        o, n1, n0 = observed(x, y)
        rows.append({"x": x, "y": y, "effect": e, "observed": o, "n1": n1, "n0": n0, "direct": x in par[y], "why": why})
ok = [r for r in rows if r["effect"] is not None]
print(f"{RUN.name} at {CUT:.0%}: {len(nodes)} nodes, {sum(len(v) for v in par.values())} arrows in the model, {len(rows)} reachable pairs, "
      f"{len(ok)} identified, {len(rows) - len(ok)} unidentified")
for r in sorted(ok, key=lambda r: -abs(r["effect"]))[:25]:
    print(f"  {'direct  ' if r['direct'] else 'via path'} do({r['x'][:34]}) -> {r['y'][:34]:34} effect {r['effect']:+.2f} | observed "
          + (f"{r['observed']:+.2f} (n {r['n1']}/{r['n0']})" if r["observed"] is not None else "n/a"))
if OUT:
    with open(OUT, "w") as f:
        f.write("X\tY\tdirect arrow\tP(Y|do(X=1))-P(Y|do(X=0))\tobserved difference\tn X=1\tn X=0\tnote\n")
        for r in sorted(rows, key=lambda r: -abs(r["effect"] or 0)):
            f.write(f"{r['x']}\t{r['y']}\t{r['direct']}\t{'' if r['effect'] is None else round(r['effect'], 3)}\t"
                    f"{'' if r['observed'] is None else round(r['observed'], 3)}\t{r['n1']}\t{r['n0']}\t{r['why']}\n")
