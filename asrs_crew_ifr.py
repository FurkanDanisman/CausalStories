"""ASRS, airline crews under IFR: near midair collisions (Events_Anomaly "Conflict NMAC") and airborne conflicts that did
not become one ("Conflict Airborne Conflict" without NMAC), so the near collision varies across the reports. Reporter:
captain or first officer (Person 1.3_Function); flight plan IFR (Aircraft 1.6_Flight Plan). Each text starts with NASA's
coding: who wrote it ('Reported by: ...', as asrs_add_reporter.py) and the classification ('NASA classification: near
midair collision.' / '... airborne conflict.').
Source: ../data/asrs/asrs-aviation-reports-{train,validation,test}.jsonl (Hugging Face elihoole/asrs-aviation-reports).
Writes asrs_crew_ifr_v1.json ([{id, text}]) and asrs_crew_ifr_v1_meta.json.   Usage: python asrs_crew_ifr.py"""
import glob, json
from pathlib import Path
R = {}
for f in sorted(glob.glob(str(Path(__file__).parent.parent / "data/asrs/asrs-aviation-reports-*.jsonl"))):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        R[r["acn_num_ACN"]] = r
crew = lambda r: any(k in (r.get("Person 1.3_Function") or "").lower() for k in ("captain", "first officer", "relief"))
ifr = lambda r: "IFR" in (r.get("Aircraft 1.6_Flight Plan") or "")
texts, meta = [], []
for acn, r in sorted(R.items()):
    a, nar = r.get("Events_Anomaly") or "", (r.get("Report 1_Narrative") or "").strip()
    if not (nar and crew(r) and ifr(r)): continue
    if "Conflict NMAC" in a: cls = "near midair collision"
    elif "Conflict Airborne Conflict" in a: cls = "airborne conflict"
    else: continue
    who = (r.get("Person 1.3_Function") or "").strip()
    texts.append({"id": f"asrs_{acn}", "text": f"Reported by: {who}.\nNASA classification: {cls}.\n\n{nar}"})
    meta.append({"id": f"asrs_{acn}", "classification": cls, "reporter_function": who, "miss_distance": r.get("Events.1_Miss Distance"),
                 "result": r.get("Events.5_Result"), "detector": r.get("Events.3_Detector"), "date": r.get("Time_Date")})
json.dump(texts, open("asrs_crew_ifr_v1.json", "w"), indent=1); json.dump(meta, open("asrs_crew_ifr_v1_meta.json", "w"), indent=1)
print(len(texts), "reports:", {c: sum(m["classification"] == c for m in meta) for c in ("near midair collision", "airborne conflict")})
