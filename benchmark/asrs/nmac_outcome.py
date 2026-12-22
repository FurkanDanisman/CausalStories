"""Near collision vs airborne conflict, airline crews under IFR (grid_asrs_crew), from the existing results only (no
model calls). The outcome is NASA's classification of each report (asrs_crew_ifr_v1_meta.json): near midair collision
(1) or airborne conflict (0). The method supplies, per report, whether each concept happened (network.json "table":
named nodes from "did it happen", other event groups from implied, participants present / absent) and the world graph.
For every concept of the world graph at the usage cut: P(near collision | concept = 1) against P(near collision |
concept = 0), over the reports where the concept is known, with Fisher's exact test, Holm-corrected over the concepts.
The two concepts that the classification line itself creates ("collision", "airborne conflict") are left out of the
test (they restate the outcome).
Writes nmac_outcome_table.tsv and nmac_outcome_world_graph.pdf (the method's world graph at the cut, plus a node
"NEAR COLLISION (NASA)" with a dotted line from every concept that differs significantly: red = more near collisions
when it happened, green = fewer; label P(near collision | happened) vs | did not happen).
Usage: python benchmark/asrs/nmac_outcome.py [cut, default 0.05]"""
import json, subprocess, sys
from pathlib import Path
from scipy.stats import fisher_exact
HERE = Path(__file__).parent; PIPE = HERE.parent.parent
sys.path.insert(0, str(PIPE))
ns = {"__file__": str(HERE.parent / "plot_gd3_world_graphs.py")}
exec(open(HERE.parent / "plot_gd3_world_graphs.py").read().split("SUPPORT = ")[0], ns)   # world_graph() as in the plots
CUT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
RUN = PIPE / "grid_asrs_crew" / "asrs_crew_ifr__gemma__llm"
OUTCOME_CONCEPTS = {"collision", "airborne conflict"}          # created by the classification line: restate the outcome
ns["CUT"] = CUT
kept, kind, usage, arr, knots, n = ns["world_graph"](RUN)
T = json.load(open(RUN / "network.json"))["table"]
y = {m["id"]: 1 if m["classification"] == "near midair collision" else 0 for m in json.load(open(PIPE / "asrs_crew_ifr_v1_meta.json"))}
base = sum(y.values()) / len(y)

rows = []
for c in sorted(kept - OUTCOME_CONCEPTS, key=lambda c: -usage[c]):
    v = {j: (T.get(j) or {}).get(c) for j in y}
    a = sum(1 for j in y if v[j] == 1 and y[j]); b = sum(1 for j in y if v[j] == 1 and not y[j])
    cc = sum(1 for j in y if v[j] == 0 and y[j]); d = sum(1 for j in y if v[j] == 0 and not y[j])
    if a + b == 0 or cc + d == 0: continue
    p = fisher_exact([[a, b], [cc, d]])[1]
    rows.append({"concept": c, "kind": kind.get(c, "event"), "usage": usage[c], "n1": a + b, "p1": a / (a + b), "n0": cc + d, "p0": cc / (cc + d), "p": p})
m, run = len(rows), 0.0                                         # Holm: running max of (m - k) * p_(k), capped at 1
for k, r in enumerate(sorted(rows, key=lambda r: r["p"])):
    run = max(run, min(1.0, (m - k) * r["p"])); r["p_holm"] = run; r["sig"] = run < 0.05

with open(HERE / "nmac_outcome_table.tsv", "w") as f:
    f.write("concept\tkind\tusage\tP(NMAC|happened)\tn happened\tP(NMAC|did not)\tn did not\tFisher p\tHolm p\n")
    for r in sorted(rows, key=lambda r: r["p"]):
        f.write(f"{r['concept']}\t{r['kind']}\t{r['usage']:.2f}\t{r['p1']:.2f}\t{r['n1']}\t{r['p0']:.2f}\t{r['n0']}\t{r['p']:.2g}\t{r['p_holm']:.2g}\n")
print(f"{len(y)} reports, {sum(y.values())} near collisions (base rate {base:.0%}); {len(rows)} concepts tested at the {CUT:.0%} cut, {sum(r['sig'] for r in rows)} significant (Holm 5%)")
for r in sorted(rows, key=lambda r: r["p"])[:20]:
    print(f"  {'*' if r['sig'] else ' '} {r['concept'][:44]:44} P(NMAC|happened) {r['p1']:.2f} (n={r['n1']:4})  P(NMAC|did not) {r['p0']:.2f} (n={r['n0']:4})  Holm p {r['p_holm']:.2g}")

# the world graph at the cut, plus the outcome node
sig = {r["concept"]: r for r in rows if r["sig"]}
show = [a for a in arr if not (a.get("ci95") and f"{a['ci95'][0]:.2f}" == "0.00" and f"{a['ci95'][1]:.2f}" == "1.00")
        and a["head"] not in OUTCOME_CONCEPTS and a["tail"] not in OUTCOME_CONCEPTS]
conn = {x for a in show for x in (a["head"], a["tail"])} | set(sig)
L = [f'digraph G {{ {ns["STYLE"]} label=<<B>Airline crews under IFR: near collisions ({sum(y.values())}) and airborne conflicts '
     f'({len(y) - sum(y.values())}), usage cut {CUT:.0%}</B><BR/>Solid: the method\'s arrows (P(child = 1 | parent = 1) for a cause, '
     f'P(child = 0 | parent = 1) for a protection). Dotted: concepts after which near collisions are significantly more (red) or less '
     f'(green) frequent, P(near collision | happened) vs | did not happen; base rate {base:.0%}.<BR/> >;']
has_parent = {a["tail"] for a in show}
for c in sorted(conn, key=lambda c: -usage.get(c, 0)):
    name = c + ("" if c in has_parent else f" ({usage.get(c, 0):.0%})")
    st = ns["PA"] if kind.get(c) == "participant" else ns["EV"]
    if c in sig: st += ", penwidth=2.5"
    L.append(f'"{c}" [label="{name}", {st}];')
L.append('"NEAR COLLISION (NASA)" [shape=box, style="rounded,filled", fillcolor="#fde2c8", color="#b35a00", penwidth=2.5, fontsize=16];')
L.append('{ rank=sink; "NEAR COLLISION (NASA)"; }')
for a in show:
    q = a.get("p_tail_given_head")
    if a["rel"] == "enables":
        L.append(f'"{a["head"]}" -> "{a["tail"]}" [label=" {q:.2f} " , color="#1f7a4d", fontcolor="#1f7a4d"];' if q is not None else f'"{a["head"]}" -> "{a["tail"]}" [color="#1f7a4d"];')
    else:
        L.append(f'"{a["head"]}" -> "{a["tail"]}" [label=" {1 - q:.2f} ", color="#b4462f", fontcolor="#b4462f", style=dashed];' if q is not None else f'"{a["head"]}" -> "{a["tail"]}" [color="#b4462f", style=dashed];')
for c, r in sig.items():
    col = "#c0392b" if r["p1"] > r["p0"] else "#27ae60"
    L.append(f'"{c}" -> "NEAR COLLISION (NASA)" [style=dotted, penwidth=2, color="{col}", fontcolor="{col}", label=" {r["p1"]:.2f} vs {r["p0"]:.2f} "];')
L.append("}")
subprocess.run(["dot", "-Tpdf", "-o", str(HERE / "nmac_outcome_world_graph.pdf")], input="\n".join(L), text=True, check=True)
print("saved", HERE / "nmac_outcome_table.tsv", "and", HERE / "nmac_outcome_world_graph.pdf")
