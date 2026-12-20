"""The score table (stories_v9/results_table_bootstrap_build/t.tex) with Causal Stories' world-graph columns taken
from another set of runs of ours. Individual scores and the other methods stay as they are (a variant run reuses the
reported runs' nodes and story graphs, so its individual scores are the same). Recomputes the bold marking of the
world-graph score within each generator, and the appendix (every usage cut).
Usage: python benchmark/results_table_variant.py <grid> <suffix> [note]  ->  stories_v9/results_table_<suffix>.pdf"""
import json, re, subprocess, sys
from pathlib import Path
HERE = Path(__file__).parent; P = HERE.parent
grid, suf = sys.argv[1], sys.argv[2]; note = sys.argv[3] if len(sys.argv) > 3 else ""
SRC = HERE / "stories_v9" / "results_table_bootstrap_build" / "t.tex"
WORLD = {"Mental health": "mental_health", "Addiction relapse": "addiction", "Eyewitness misidentification": "eyewitness"}
GEN = {"Gemma 4 31B": "gemma", "Qwen 3.5 27B": "qwen", "Llama 3.3 70B": "llama70", "gpt-oss-20b": "gptoss"}
CUTS = [0, 5, 10, 15, 20, 25, 30]

def ev(w, g, c):
    f = P / grid / f"{w}__{g}__llm" / f"evaluation_gemma-4-31b-it_flip_cut{c:02d}.json"
    return json.load(open(f))["aggregated"] if f.exists() else None

L = SRC.read_text().split("\n"); out = []; w = g = None; block = []; appendix = False
def flush():
    """bold the best world-graph score among the rows of one generator block"""
    sc = []
    for i, l in enumerate(block):
        c = l.rstrip(" \\").split(" & ")
        v = re.sub(r"\\textbf\{([^}]*)\}", r"\1", c[-1]).strip()
        try: sc.append((float(v), i))
        except ValueError: pass
    best = max((s for s, _ in sc), default=None)
    for i, l in enumerate(block):
        c = l.rstrip(" \\").split(" & ")
        v = re.sub(r"\\textbf\{([^}]*)\}", r"\1", c[-1]).strip()
        if best is not None and any(s == best and j == i for s, j in sc): v = r"\textbf{" + v + "}"
        c[-1] = v; out.append(" & ".join(c) + r" \\")
    block.clear()
for l in L:
    m = re.match(r"\\subsection\*\{(.*)\}", l)
    if m and m.group(1) in WORLD: w = WORLD[m.group(1)]
    if l.startswith(r"\section*{Appendix"): appendix = True
    if l.startswith(r"\section*{Results"): out.append(l); out.append(note); continue
    m = re.search(r"Generator: (.*?)\}", l)
    if m and not appendix:
        flush(); g = GEN[m.group(1)]
    if not appendix and l.startswith(r"\quad "):
        if l.startswith(r"\quad Causal Stories &"):
            c = l.rstrip(" \\").split(" & "); a = ev(w, g, 10)
            c[4:8] = [f"{a['node_F1']:.2f}", f"{a['arrows']:.2f}", f"{a['sid']:.2f}", f"{a['score']:.2f}"] if a else ["--", "--", "--", "not finished"]
            l = " & ".join(c) + r" \\"
        block.append(l); continue
    if not appendix and block and not l.startswith(r"\quad "): flush()
    if appendix:
        name = l.split(" & ")[0]
        if name in GEN and w:
            cells = []
            for c in CUTS:
                a = ev(w, GEN[name], c)
                cells.append("not finished" if a is None else f"{a['score']:.2f} / {(a['node_F1'] * a['arrows'] * a['sid'] * a['kl_score']) ** 0.25:.2f}")
            l = name + " & " + " & ".join(cells) + r" \\"
    out.append(l)
flush()
b = HERE / "stories_v9" / f"results_table_{suf}_build"; b.mkdir(exist_ok=True)
(b / "t.tex").write_text("\n".join(out))
r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "t.tex"], cwd=b, capture_output=True, text=True)
(b / "t.pdf").replace(HERE / "stories_v9" / f"results_table_{suf}.pdf"); print(HERE / "stories_v9" / f"results_table_{suf}.pdf")
