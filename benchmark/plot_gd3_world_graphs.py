"""World graphs of the GD3 profile runs (grid_gd3), as the method reports them: the concepts named in at least
CUT of a profile's answers, Step 7 (cycles resolved, main graph) and the shortcut check, exactly as the scorer
builds the world graph (evaluate_run.py), without a judge (real answers have no true world). Arrow labels, as in the
true world graphs: P(child = 1 | parent = 1) for a cause, P(child = 0 | parent = 1) for a protection, counted over the
answers where both are known (Step 8, per arrow); a parent node (no arrow into it) shows the share of answers that name
it. Nodes carry the method's own group names. An arrow whose 95% interval (Step 6) shows as exactly
[0.00, 1.00] is not drawn; an arrow from one answer (no interval) is; concepts without a drawn arrow are not shown.
Layout: left to right, people and organisations in the first column, concepts with no arrow out in the last, each
column ordered by usage; the groups are listed top to bottom, one page per usage threshold.
Usage: python benchmark/plot_gd3_world_graphs.py [--support] [--cuts=0.05,0.10] [profile ...]
       ->  benchmark/gd3/gd3_world_graphs_conditional.pdf, or with --support (arrow labels = Step 6's estimate of the
           arrow's answer with its 95% interval and n, the number of answers behind it)
       ->  benchmark/gd3/gd3_world_graphs_arrow_probability.pdf"""
import json, glob, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).parent; PIPE = HERE.parent
sys.path.insert(0, str(PIPE)); from pipeline import matrix
CUT = 0.10
TITLES = {"confident_adopters": "Confident adopters", "ambivalent_adopters": "Ambivalent adopters",
          "nonregular_optimists": "Non-regular optimists", "skeptical_users": "Skeptical users", "intermediate": "Intermediate"}
# other runs (e.g. ASRS): PLOT_RUNS="<run dir>=<title>;...", PLOT_OUT=<folder>, PLOT_NAME=<file prefix>, PLOT_UNIT (answers)
RUNS = [x.split("=", 1) for x in os.environ.get("PLOT_RUNS", "").split(";") if x]
if RUNS:
    TITLES = {r: t for r, t in RUNS}
PREFIX = os.environ.get("PLOT_NAME", "gd3_world_graphs"); UNIT = os.environ.get("PLOT_UNIT", "answers")
OUTDIR = Path(os.environ.get("PLOT_OUT", Path(__file__).parent / "gd3")).resolve()   # absolute: LaTeX runs inside it
NAME = lambda support: PREFIX + "_" + ("arrow_probability" if support else "conditional")
COMPACT = os.environ.get("PLOT_COMPACT") == "1"     # no forced first / last column, closer columns: shorter arrows
DISPLAY = {}                                         # the method's own names (no renaming)
STYLE = '''graph [rankdir=LR, nodesep=0.3, ranksep=1.3, pad=0.3, fontname="Helvetica", labelloc=t, labeljust=l, fontsize=22, bgcolor="white"];
node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=13, margin="0.18,0.10", penwidth=1.2];
edge [fontname="Helvetica", fontsize=12, arrowsize=0.9];'''
EV = 'fillcolor="#e3f1e7", color="#3d7a55"'; PA = 'fillcolor="#dde8f7", color="#2d5fa8"';   # event / person or organisation


def world_graph(run):
    abst = json.load(open(run / "abstraction.json")); net = json.load(open(run / "network.json"))
    graphs = [json.load(open(f)) for f in sorted(glob.glob(str(run / "*__gemma-kev.chain.json")))]
    usage = matrix.usage(run, abst, graphs)
    kept = {c for c, u in usage.items() if u >= CUT}
    kind = {c: d.get("kind", "event") for c, d in abst["concepts"].items()}
    arr = [a for a in net["network"]["arrows"] if a["head"] in kept and a["tail"] in kept and kind.get(a["tail"], "event") != "participant"]
    res = matrix.resolve(arr, matrix.cells(run, abst, graphs, ids=True)["chain"], kept)
    arr, _ = matrix.prune_shortcuts(res["main_arrows"], net["table"])
    return kept, kind, usage, arr, res["knots"], len(graphs)


SUPPORT = "--support" in sys.argv
KEEP_ARROWS = {("intermediate", "utilization of AI tools", "human interpersonal support")}   # drawn although [0.00, 1.00] (Furkan, 2026-12-16)
CUTS = [a for a in sys.argv[1:] if a.startswith("--cuts=")]                 # --cuts=0,0.05,0.10,0.15: one PDF, a page per cut
if CUTS:
    rest = [a for a in sys.argv[1:] if not a.startswith("--cuts=")]; parts = []
    for c in CUTS[0].split("=")[1].split(","):
        subprocess.run([sys.executable, __file__, f"--cut={c}", *rest], check=True, stdout=subprocess.DEVNULL)
        parts.append(str(OUTDIR / f"{NAME('--support' in rest)}_cut{round(float(c) * 100):02d}.pdf"))
    final = OUTDIR / f"{NAME('--support' in rest)}.pdf"
    subprocess.run(["pdfunite", *parts, str(final)], check=True); [os.remove(x) for x in parts]
    print("saved", final); sys.exit()
CUTARG = [a for a in sys.argv[1:] if a.startswith("--cut=")]                 # --cut=0.05: usage threshold of Step 5
if CUTARG:
    CUT = float(CUTARG[0].split("=")[1])
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
SUFFIX = f"_cut{round(CUT * 100):02d}" if CUTARG else ""
pages = []
out = OUTDIR; out.mkdir(parents=True, exist_ok=True)
for p in (ARGS or list(TITLES)):
    run = PIPE / p if RUNS else PIPE / "grid_gd3" / f"gd3_q18_{p}__gemma__llm"
    if not (run / "network.json").exists():
        print(f"skip {p}: no network.json (matrix step not run)"); continue
    kept, kind, usage, arr, knots, n = world_graph(run)
    # drawing only: leave out an arrow whose 95% interval shows as exactly [0.00, 1.00] (no information); n = 1 stays
    arr = [a for a in arr if (p, a["head"], a["tail"]) in KEEP_ARROWS
           or not (a.get("ci95") and f"{a['ci95'][0]:.2f}" == "0.00" and f"{a['ci95'][1]:.2f}" == "1.00")]
    conn = {x for a in arr for x in (a["head"], a["tail"])}
    st = STYLE.replace("ranksep=1.3", "ranksep=0.6").replace("nodesep=0.3", "nodesep=0.2") if COMPACT else STYLE
    L = [f'digraph G {{ {st} label=<<B>{TITLES[p]}</B>  ({n} {UNIT})<BR/> >;']
    has_parent = {a["tail"] for a in arr}; has_child = {a["head"] for a in arr}
    for c in sorted(conn, key=lambda c: -usage[c]):           # input order = order within a column: most used first
        name = DISPLAY.get(c, c) + ("" if c in has_parent else f" ({usage[c]:.0%})")   # parent nodes: share naming them
        L.append(f'"{c}" [label="{name}", {PA if kind.get(c) == "participant" else EV}];')
    first = [c for c in conn if kind.get(c) == "participant"]; last = [c for c in conn if c not in has_child and c not in first]
    for group, rank in ((first, "source"), (last, "sink")):
        if group and not COMPACT:
            L.append("{ rank=" + rank + "; " + " ".join(f'"{c}";' for c in sorted(group, key=lambda c: -usage[c])) + " }")
    for a in arr:
        q = a.get("p_tail_given_head"); nn = a.get("n_head") or 0
        if SUPPORT:
            ci = a.get("ci95")
            lab = f"{a['estimate']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}], n = {a['n']}" if ci else f"{a['estimate']:.2f}, n = 1"
        if a["rel"] == "enables":
            lab = lab if SUPPORT else (f"{q:.2f}" if q is not None else "")
            L.append(f'"{a["head"]}" -> "{a["tail"]}" [label=" {lab} ", color="#1f7a4d", fontcolor="#1f7a4d"];')
        else:
            lab = lab if SUPPORT else (f"{1 - q:.2f}" if q is not None else "")
            L.append(f'"{a["head"]}" -> "{a["tail"]}" [label=" {lab} ", color="#b4462f", fontcolor="#b4462f", style=dashed];')
    L.append("}")
    f = out / f"_wg_{Path(p).name}_{'s' if SUPPORT else 'c'}{SUFFIX}.pdf"; subprocess.run(["dot", "-Tpdf", "-o", str(f)], input="\n".join(L), text=True, check=True); pages.append(str(f))
    print(f"{p}: {n} answers, {len(kept)} concepts kept at {CUT:.0%}, {len(conn)} in the graph, {len(arr)} arrows, knots {[len(k['concepts']) for k in knots]}")
if pages:                                         # the groups listed top to bottom, every graph at its natural size
    head = ("Arrow probability [95\\% interval], n" if SUPPORT else "Conditional probability on each arrow") + \
           f" \\quad Usage threshold {CUT:.0%}".replace("%", "\\%")
    tex = [r"\documentclass{article}\usepackage[paperwidth=200in,paperheight=400in,margin=1in]{geometry}\usepackage{graphicx}"
           r"\usepackage[scaled]{helvet}\renewcommand{\familydefault}{\sfdefault}\pagestyle{empty}\begin{document}\raggedright",
           r"{\fontsize{30}{36}\selectfont " + head + r"}\par\vspace{2em}"]
    for x in pages:
        tex.append(r"\includegraphics{" + x + r"}\par\vspace{5em}")
    tex.append(r"\end{document}")
    (out / "_side.tex").write_text("\n".join(tex))
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "_side.tex"], cwd=out, capture_output=True)
    subprocess.run(["pdfcrop", "--margins", "12", str(out / "_side.pdf"), str(out / f"{NAME(SUPPORT)}{SUFFIX}.pdf")], capture_output=True, check=True)
    os.remove(out / "_side.pdf")
    for x in pages + [str(out / f"_side.{e}") for e in ("tex", "aux", "log")]:
        if os.path.exists(x): os.remove(x)
    print("saved", out / f"{NAME(SUPPORT)}{SUFFIX}.pdf")
