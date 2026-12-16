"""NASA ASRS near midair collision (NMAC) reports in two groups for Causal Stories, by the reporting aircraft's flight
rules (field "Aircraft 1.6_Flight Plan"):
  ifr  flight plan IFR: the controller keeps the aircraft apart from other traffic (mostly air carriers)
  vfr  flight plan VFR or None: the pilot keeps apart by sight, often without talking to a controller (mostly
       personal and flight-school flights)
Reports with no flight plan entry or SVFR are left out. Source: the ASRS copy on Hugging Face
(elihoole/asrs-aviation-reports, Apache-2.0; 47,723 reports, 2012-2022, de-identified by NASA), files
asrs-aviation-reports-{train,validation,test}.jsonl. A report is an NMAC when "Events_Anomaly" contains
"Conflict NMAC". The text is the first reporter's narrative, unchanged.
Writes asrs_nmac_<group>_v1.json (the texts file of the cluster job: id, text) and asrs_nmac_<group>_v1_meta.json
(NASA's coded fields per report: synopsis, primary problem, contributing factors, human factors, detector, result,
operator, flight phase, reporter function).
Usage: python asrs_nmac_groups.py [folder with the three jsonl files]"""
import glob, json, os, sys
from collections import Counter

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Desktop/CausalStories/data/asrs")
R = {}
for f in sorted(glob.glob(os.path.join(SRC, "asrs-aviation-reports-*.jsonl"))):
    for line in open(f):
        if line.strip():
            r = json.loads(line); R[r["acn_num_ACN"]] = r
N = [r for r in R.values() if "Conflict NMAC" in r.get("Events_Anomaly", "") and r["Report 1_Narrative"].strip()]


def group(r):
    p = r.get("Aircraft 1.6_Flight Plan", "")
    return "ifr" if p == "IFR" else "vfr" if p in ("VFR", "None") else None


META = {"synopsis": "Report 1.2_Synopsis", "primary_problem": "Assessments.1_Primary Problem",
        "contributing_factors": "Assessments_Contributing Factors / Situations", "human_factors": "Person 1.7_Human Factors",
        "detector": "Events.3_Detector", "result": "Events.5_Result", "operator": "Aircraft 1.1_Aircraft Operator",
        "flight_phase": "Aircraft 1.9_Flight Phase", "reporter_function": "Person 1.3_Function", "date": "Time_Date"}
for g in ("ifr", "vfr"):
    G = sorted((r for r in N if group(r) == g), key=lambda r: int(r["acn_num_ACN"]))
    json.dump([{"id": f"nmac_{r['acn_num_ACN']}", "text": r["Report 1_Narrative"].strip()} for r in G],
              open(f"asrs_nmac_{g}_v1.json", "w"), indent=1, ensure_ascii=False)
    json.dump([{"id": f"nmac_{r['acn_num_ACN']}", **{k: r.get(v, "") for k, v in META.items()}} for r in G],
              open(f"asrs_nmac_{g}_v1_meta.json", "w"), indent=1)
    print(f"{g}: {len(G)} reports  (operators {Counter(r['Aircraft 1.1_Aircraft Operator'] for r in G).most_common(3)})")
print(f"left out (no flight plan entry or SVFR): {sum(1 for r in N if group(r) is None)} of {len(N)} NMAC reports")
