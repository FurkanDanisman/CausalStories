#!/usr/bin/env python3
"""Results PDF for the v7 benchmark runs (grid_v7/): graphs with their scores.

Individual graphs: 10 stories per world (the same stories for every method), each shown as its true graph,
then Causal Stories, Per-story prompting and Causal Map for each generator, with node F1, arrows and story score.
Aggregated graphs: per world and generator, the true world graph, Causal Stories (grouping procedure) and, in the appendix, Causal Stories with LLM grouping (Kev
procedure) at every usage cut, then Causal Map and Whole-corpus prompting as they output them (no usage cut: the cut is a step of our method), with node F1, arrows,
SID, score, and KL for ours. Every graph is drawn exactly as the method output it (its own names; no renaming). Green arrow: enables; red: blocks.
Usage: python benchmark/plot_results_v7.py  ->  benchmark/stories_v7/results_individual.pdf, results_aggregated.pdf"""
import json, random, subprocess, sys
from pathlib import Path

HERE = Path(__file__).parent
import os
GRID = HERE.parent / os.environ.get("COMP_GRID", "grid_v11")      # competing methods
CS = os.environ.get("COMP_SUFFIX", "-llm")                         # their run folders: <world>__<gen>__C1<CS>
OURS = HERE.parent / os.environ.get("OURS_GRID", "grid_v8")      # our runs
STORIES = os.environ.get("STORIES", "stories_v8")
SUFFIX = os.environ.get("PDF_SUFFIX", "")


# Newer runs of ours for one generator, first existing wins: gemma=grid_v9 (new causal-edge definition; homelessness
# only so far), then grid_v8c (Gemma's grouping rerun with the new opposite question)
OURS_BY_GEN = dict(x.split("=") for x in os.environ.get("OURS_BY_GEN", "gemma=grid_v11,qwen=grid_v11,llama70=grid_v11,gptoss=grid_v11").split(",") if x)


def ours(run):
    return run.endswith("__llm") or run.endswith("__llm-llmgroup")


def world_of(run):
    return run.split("__")[2] if run.startswith("agg__") else run.split("__")[0]


def base(run):
    if world_of(run) in WORLD_GRID:
        return HERE.parent / WORLD_GRID[world_of(run)]
    """Our runs (<world>__<gen>__llm or __llm-llmgroup) come from OURS (grouping procedure: OURS_BY_GEN's grid for that
    generator); the others from GRID."""
    if run.endswith("__llm") and run.split("__")[1] in OURS_BY_GEN:
        for g in OURS_BY_GEN[run.split("__")[1]].split(":"):
            if (HERE.parent / g / run).exists():
                return HERE.parent / g
    return OURS if ours(run) else GRID
OUT = HERE / STORIES / "results_build"
SLUG = "gemma-4-31b-it"
CUTS = [0, 5, 10, 15, 20, 25, 30]
GENS = {"gemma": "Gemma 4 31B", "qwen": "Qwen 3.5 27B", "llama70": "Llama 3.3 70B", "gptoss": "gpt-oss-20b"}
WORLDS = {k: v for k, v in {"homelessness": "Homelessness", "mental_health": "Mental health", "addiction": "Addiction relapse", "eyewitness": "Eyewitness misidentification"}.items()
          if k in os.environ.get("PLOT_WORLDS", "mental_health,addiction").split(",")}
WORLD_GRID = dict(x.split("=") for x in os.environ.get("WORLD_GRID", "addiction=grid_v12").split(",") if x)   # a world run in its own grid
POS = {"carries out", "enables", "risk"}
sys.path.insert(0, str(HERE)); import worlds_random as R
STYLE = '''graph [rankdir=TB, nodesep=0.25, ranksep=0.45, pad=0.15, fontname="Helvetica"];
node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, margin="0.12,0.06", fillcolor="#ffffff", color="#5c6763"];
edge [fontname="Helvetica", fontsize=10, arrowsize=0.8];'''
EXTRA = 'fillcolor="#eeeeee", color="#999999", fontcolor="#666666"'
PLUS, MINUS = 'color="#1f7a4d", fontcolor="#1f7a4d"', 'color="#b4462f", fontcolor="#b4462f"'


def ev(run, cut):
    """Ours: the evaluation with KL computed correctly (a group stated the other way round, e.g. 'employment' for
    'job loss', is compared with its true node with the values flipped; only KL differs from the plain evaluation)."""
    f = base(run) / run / f"evaluation_{SLUG}{'_flip' if ours(run) else ''}_cut{cut:02d}.json"
    return json.load(open(f)) if f.exists() else None


def dot(name, nodes, edges):
    """nodes: {name: extra?}; edges: [(u, v, '+'/'-', label)]."""
    L = [f"digraph G {{ {STYLE}"]
    for n, extra in nodes.items():                               # extra: True = grey, "green" / "red" = true value
        st = {"green": 'fillcolor="#cfeccf", color="#2e7d32"', "red": 'fillcolor="#f6cfcf", color="#b23b3b"'}.get(extra, EXTRA if extra else "")
        L.append(f'"{n}" [{st}];')
    for e in edges:
        u, v, s, lab = e[:4]
        style = ', style=dashed, color="#8a8a8a", fontcolor="#8a8a8a", arrowhead=' + ("normal" if s == "+" else "tee") if len(e) > 4 and e[4] else ""
        L.append(f'"{u}" -> "{v}" [{PLUS if s == "+" else MINUS}{", label=" + chr(34) + lab + chr(34) if lab else ""}{style}];')
    L.append("}")
    f = OUT / f"{name}.pdf"
    subprocess.run(["dot", "-Tpdf", "-o", str(f)], input="\n".join(L), text=True, check=True)
    return f.name


def esc(s):
    return s.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")


def fig(f, cap, h="0.27"):
    return (r"\begin{minipage}{\linewidth}\centering\includegraphics[width=\linewidth,height=" + h +
            r"\textheight,keepaspectratio]{" + f + r"}\par\small " + cap + r"\end{minipage}\par\medskip")


def individual(w, sid, run, tag):
    """A method's story graph exactly as it output it (its own node names), with its scores."""
    e = ev(run, 10)
    gf = base(run) / run / f"{sid}__gemma-kev.chain.json"
    if not gf.exists():                                      # a run not finished yet
        return None, "pending"
    g = json.load(open(gf))
    r = e["individual"][sid] if e else "pending"
    kinds = g.get("kinds") or {}
    nodes = {n: False for n in g["nodes"]}
    edges = [(x["head"], x["tail"], "+" if x["rel"] == "enables" else "-", "")         # no influence arrows (event -> participant)
             for x in g["edges"] if kinds.get(x["tail"], "event") != "participant"]
    for u, v, *_ in edges:
        nodes.setdefault(u, False); nodes.setdefault(v, False)
    f = dot(f"ind_{tag}_{sid}", nodes, edges)
    if r == "pending":
        return f, "not judged yet (ground truth updated)"
    if r is None:
        return f, "not scored: the story's true graph has no arrow"
    return f, f"node F1 {r['node_F1']:.2f} $\\cdot$ arrows {r['arrows']:.2f} $\\cdot$ story score \\textbf{{{r['score']:.2f}}}"


def merge_same(nodes, arrows):
    """Display only: boxes with the same name apart from a " (n)" suffix (the naming step gave them the same name) are
    drawn as one box when they have exactly the same arrows (same neighbours, direction and sign) or an arrow between
    them (that arrow is dropped); an arrow's estimates are averaged; conflicting signs between the same two boxes:
    the higher estimate is kept. Returns (nodes, arrows)."""
    import re
    while True:
        base = lambda n: re.sub(r" \(\d+\)$", "", n)
        sig = {n: frozenset([("in", base(x["head"]), x["rel"]) for x in arrows if x["tail"] == n] +
                            [("out", base(x["tail"]), x["rel"]) for x in arrows if x["head"] == n]) for n in nodes}
        linked = {(x["head"], x["tail"]) for x in arrows} | {(x["tail"], x["head"]) for x in arrows}
        ren = {}
        for n in nodes:                                          # same name and (same arrows, or an arrow between them)
            same = [m for m in nodes if m != n and base(m) == base(n) and (sig[m] == sig[n] or (m, n) in linked)
                    and m not in ren and n not in ren]
            for m in same:
                ren[m] = n
        if not ren:
            return nodes, arrows
        nodes = [n for n in nodes if n not in ren]
        merged = {}
        for x in arrows:
            h, t = ren.get(x["head"], x["head"]), ren.get(x["tail"], x["tail"])
            if h == t:                                           # the arrow between the two halves: dropped
                continue
            merged.setdefault((h, t, x["rel"]), []).append(x["estimate"])
        best = {}                                                # conflicting signs between the same two boxes:
        for (h, t, r), v in merged.items():                      # keep the one with the higher estimate
            e = sum(v) / len(v)
            if (h, t) not in best or e > best[(h, t)][1]:
                best[(h, t)] = (r, e)
        arrows = [{"head": h, "tail": t, "rel": r, "estimate": e} for (h, t), (r, e) in best.items()]


def aggregated(run, cut, tag, labels=True):
    """A method's world graph exactly as it output it at this cut (its own group names; ours: after Steps 7-8).
    labels: write the arrow's estimate on it (ours only: the other methods' numbers are not probabilities)."""
    e = ev(run, cut)
    if e is None or e["aggregated"] is None:
        return None, "not judged yet (ground truth updated)"
    a = e["aggregated"]
    own = a["own_graph"]
    shown_nodes, shown_arrows = merge_same(list(own["nodes"]), own["arrows"])
    nodes = {n: False for n in shown_nodes}
    edges = []
    for x in shown_arrows:
        nodes.setdefault(x["head"], False); nodes.setdefault(x["tail"], False)
        edges.append((x["head"], x["tail"], "+" if x["rel"] == "enables" else "-", f'{x["estimate"]:.2f}' if labels else ""))
    f = dot(f"agg_{tag}_{cut:02d}", nodes, edges)
    cap = (f"{len(own['nodes'])} groups kept $\\cdot$ node F1 {a['node_F1']:.2f} $\\cdot$ arrows {a['arrows']:.2f} "
           f"$\\cdot$ SID {a['sid']:.2f} $\\cdot$ score \\textbf{{{a['score']:.2f}}}")
    if a.get("kl_score") is not None:
        cap += f" $\\cdot$ score with KL \\textbf{{{(a['node_F1'] * a['arrows'] * a['sid'] * a['kl_score']) ** 0.25:.2f}}}"
    return f, cap


def true_story(w, s):
    nodes = {n: ("green" if v else "red") for n, v in s["truth"]["nodes"].items()}
    edges = [(u, v, "+" if k in POS else "-", "") for u, v, k in s["truth"]["arrows"]]
    return dot(f"true_{s['id']}", nodes, edges)


def true_world(w):
    """The true world graph; on a cause P(child = 1 | parent = 1), on a protection P(child = 0 | parent = 1), among storytellers (as world_graphs.pdf)."""
    root, mech = R.graph(w)
    vals = [s["values"] for s in R.draw_stories(w, 50_000, seed=1)]
    cond = lambda v, u, c=1: sum(x[v] == c for x in vals if x[u]) / max(1, sum(x[u] for x in vals))   # P(child = c | parent = 1)
    nodes = {n: False for n in list(root) + list(mech)}
    edges = [(u, v, "+", f"{cond(v, u):.2f}") for v, (en, bl) in mech.items() for u in en] + \
            [(u, v, "-", f"{cond(v, u, 0):.2f}") for v, (en, bl) in mech.items() for u in bl]   # protection: P(child = 0 | parent = 1)
    return dot(f"true_world_{w}", nodes, edges)


HEAD = r"\documentclass[10pt]{article}\usepackage[margin=0.6in]{geometry}\usepackage{graphicx}\usepackage[T1]{fontenc}\begin{document}"
NOTE = (r"Every method's graph is drawn exactly as the method output it, with its own node and group names (no renaming). "
        r"Scores: the judge (Gemma 4 31B) matches nodes to the true nodes only for scoring. Green arrow: enables; red arrow: blocks.")


def cell(f, cap, h):
    body = (r"\includegraphics[width=\linewidth,height=" + h + r"\textheight,keepaspectratio]{" + f + "}") if f else ""
    return r"\begin{minipage}[t]{0.49\linewidth}\centering " + body + r"\par\small " + cap + r"\end{minipage}"


def grid(cells, h):
    """2 x 2: cells[0] top left, cells[1] top right, cells[2] bottom left, cells[3] bottom right."""
    return (r"\noindent" + cell(*cells[0], h) + r"\hfill" + cell(*cells[1], h) + r"\par\bigskip\noindent" +
            cell(*cells[2], h) + r"\hfill" + cell(*cells[3], h) + r"\par\medskip")


def build(name, tex):
    (OUT / f"{name}.tex").write_text("\n".join(tex + [r"\end{document}"]))
    subprocess.run(["pdflatex", "-interaction=nonstopmode", f"{name}.tex"], cwd=OUT, capture_output=True)
    (OUT / f"{name}.pdf").replace(HERE / STORIES / f"{name}{SUFFIX}.pdf")
    print("saved", HERE / STORIES / f"{name}{SUFFIX}.pdf")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # ---------------- individual graphs: 2 x 2 per story (true | ours / per-story | Causal Map)
    tex = [HEAD, r"\section*{Individual graphs}", NOTE + r" 10 stories per world, the same for every method. Top left: the "
           r"story's true graph; top right: Causal Stories; bottom left: Per-story prompting; bottom right: Causal Map. "
           r"their story graphs (they differ only in grouping). Story score = geometric mean of node F1 and arrows."]
    for w, wt in WORLDS.items():
        S = {s["id"]: s for s in json.load(open(HERE / STORIES / f"{w}.json"))}
        pick = sorted(random.Random(21).sample(sorted(S), 10))
        for g, gt in GENS.items():
            for sid in pick:
                s = S[sid]
                tex.append(r"\clearpage\subsection*{" + wt + " -- " + gt + " -- " + sid + r"}\noindent\textit{``" + esc(s["text"]) + r"''}\par\medskip")
                cells = [(true_story(w, s), r"\textbf{True graph}")]
                for lab, run in [("Causal Stories", f"{w}__{g}__llm"), ("Per-story prompting", f"{w}__{g}__C1{CS}"),
                                 ("Causal Map", f"{w}__{g}__C5{CS}")]:
                    f, cap = individual(w, sid, run, f"{g}_{lab.replace(chr(32), chr(95))}")
                    cells.append((f, f"\\textbf{{{lab}}}\\\\" + cap))
                tex.append(grid(cells, "0.3"))
    build("results_individual", tex)
    # ---------------- aggregated graphs: 2 x 2 at the 10% cut (ours), appendix: every other cut
    tex = [HEAD, r"\section*{Aggregated graphs}", os.environ.get("RESULTS_NOTE", "") + NOTE + r" Boxes with the same name and either exactly the same arrows or an arrow between them are drawn as one (the arrow between them dropped; estimates averaged; conflicting signs: the higher estimate kept)."
           r" Top left: the true world graph (arrow labels among storytellers: P(child = 1 | parent = 1) for a cause, P(child = 0 | parent = 1) for a protection"
           r"); top right: Causal Stories at the 10\% usage cut (a group is kept if at least 10\% of stories name it themselves); bottom left: Causal Map "
           r"and bottom right: Whole-corpus prompting, as they output them (the usage cut is a step of our method only). Score = geometric mean of node F1, arrows and SID (comparable across methods); score with KL (Causal Stories "
           r"only, the only method with conditional probabilities) = geometric mean of node F1, arrows, SID and $\\exp(-\\mathrm{KL})$, "
           r"where a group stated the other way round (e.g. `employment' for `job loss') is compared with its true node with the values flipped. "
           r"All methods and generators: the v11 runs (Causal Stories: new causal-edge definition and the tie question in the grouping); Appendix A: the earlier LLM-grouping runs (Gemma, Qwen). Causal Stories' arrows are labelled with its estimate; the other methods' arrows carry no number (they output none: Causal Map's link weight is only the share of stories that mention the link, and Whole-corpus prompting gives no weight). Appendix A: Causal Stories with LLM grouping instead of its grouping procedure (Gemma and Qwen only); Appendix B: Causal Stories at every other cut."]
    MAIN = ("Causal Stories", "llm", "B", 10)                                    # main text: grouping B (Kev procedure), 10% cut
    APPX = ("Causal Stories with LLM grouping", "llm-llmgroup", "A", 10)          # appendix: grouping A, then every other cut

    def page(w, wt, g, gt, lab, suf, t, mc):
        comp = []
        for cl, run in [("Causal Map", f"agg__C5agg__{w}__{g}__C5{CS}"), ("Whole-corpus prompting", f"{w}__{g}__C6{CS}")]:
            f, cap = aggregated(run, 0, f"{w}_{g}_{cl.replace(chr(32), chr(95))}", labels=False)
            comp.append((f, f"\\textbf{{{cl}}}\\\\" + cap))
        f, cap = aggregated(f"{w}__{g}__{suf}", mc, f"{w}_{g}_{t}")
        tex.append(r"\clearpage\subsection*{" + wt + " -- " + gt + r"}")
        tex.append(grid([(true_world(w), r"\textbf{True world graph}"), (f, f"\\textbf{{{lab}}}\\\\" + cap)] + comp, "0.38"))

    def cuts(w, wt, g, gt, lab, suf, t, skip):
        tex.append(r"\clearpage\subsection*{" + wt + " -- " + gt + " -- " + lab + r"}")
        cs = [c for c in CUTS if c != skip]
        for i in range(0, len(cs), 4):
            cells = []
            for c in cs[i:i + 4]:
                f, cap = aggregated(f"{w}__{g}__{suf}", c, f"{w}_{g}_{t}")
                cells.append((f, f"\\textbf{{{c}\\% cut}}\\\\" + cap))
            while len(cells) < 4: cells.append((None, ""))
            tex.append(grid(cells, "0.36") + r"\clearpage")

    for w, wt in WORLDS.items():
        for g, gt in GENS.items():
            page(w, wt, g, gt, *MAIN)
    tex.append(r"\clearpage\appendix\section*{Appendix A: Causal Stories with LLM grouping (10\% cut)}")
    for w, wt in WORLDS.items():
        for g, gt in GENS.items():
            if (base(f"{w}__{g}__llm-llmgroup") / f"{w}__{g}__llm-llmgroup").exists():   # LLM grouping: Gemma, Qwen only
                page(w, wt, g, gt, *APPX)
    tex.append(r"\clearpage\section*{Appendix B: Causal Stories at every other usage cut}")
    for w, wt in WORLDS.items():
        for g, gt in GENS.items():
            cuts(w, wt, g, gt, "Causal Stories", "llm", "B", 10)
            if (base(f"{w}__{g}__llm-llmgroup") / f"{w}__{g}__llm-llmgroup").exists():
                cuts(w, wt, g, gt, "Causal Stories with LLM grouping", "llm-llmgroup", "A", 10)
    build("results_aggregated", tex)


if __name__ == "__main__":
    main()
