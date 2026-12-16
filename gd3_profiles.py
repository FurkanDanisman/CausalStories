"""GD3 question 18 answers grouped into the five participant profiles of the AI-use x attitude grouping
(967 participants with valid answers to both questions; ~/Downloads/image (4).png):
  use       column 15: "how often have you personally chosen to use an AI system in your personal life?"
            frequent = daily or weekly; infrequent = monthly, annually or never
  attitude  column 26: "overall impact on society of AI systems that can outperform humans on most economically
            valuable work": optimistic = benefits outweigh risks; concerned = risks outweigh benefits;
            intermediate = risks and benefits are equal
  profiles  confident adopters (frequent, optimistic), ambivalent adopters (frequent, concerned), non-regular
            optimists (infrequent, optimistic), skeptical users (infrequent, concerned), intermediate.
Answer q18_r<n> is row n of GD3_participants.csv. Writes gd3_profiles.json (id -> profile) and one texts file per
profile, gd3_q18_<profile>_v1.json (the texts file of the cluster job), with the answers of gd3_all_q18.json (the
English version of every answer; answers in other languages are translated in the survey data).
Usage: python gd3_profiles.py [path to GD3_participants.csv]"""
import json, sys
import pandas as pd

CSV = sys.argv[1] if len(sys.argv) > 1 else "/Users/furkandanisman/Downloads/GD3_participants.csv"
df = pd.read_csv(CSV)
use_c, att_c = df.columns[15], df.columns[26]
assert "personally chosen to use an AI system in your personal life" in use_c and "outperform humans" in att_c


def profile(u, a):
    u, a = str(u), str(a)
    if u == "--" or a == "--" or u == "nan" or a == "nan":
        return None
    if "equal" in a:
        return "intermediate"
    freq = u in ("daily", "weekly"); opt = a.startswith("Benefits")
    return {(True, True): "confident_adopters", (True, False): "ambivalent_adopters",
            (False, True): "nonregular_optimists", (False, False): "skeptical_users"}[(freq, opt)]


P = {f"q18_r{i}": profile(df.iloc[i][use_c], df.iloc[i][att_c]) for i in range(len(df))}
json.dump(P, open("gd3_profiles.json", "w"), indent=1)
ans = json.load(open("gd3_all_q18.json"))
out = {}
for a in ans:
    g = P.get(a["id"])
    if g: out.setdefault(g, []).append(a)
for g, items in out.items():
    json.dump(items, open(f"gd3_q18_{g}_v1.json", "w"), indent=1, ensure_ascii=False)
from collections import Counter
cp = Counter(v for v in P.values() if v); ca = Counter(P.get(a["id"]) for a in ans)
print(f"{'profile':22} {'participants':>12} {'with a q18 answer':>18}")
for g in ["confident_adopters", "ambivalent_adopters", "nonregular_optimists", "skeptical_users", "intermediate"]:
    print(f"{g:22} {cp[g]:12} {ca[g]:18}")
print(f"{'total':22} {sum(cp.values()):12} {sum(ca[g] for g in cp):18}   (q18 answers without a profile: {ca[None]})")
