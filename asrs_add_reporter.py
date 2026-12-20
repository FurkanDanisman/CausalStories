"""ASRS texts v2: each report starts with NASA's coding of who wrote it (reporter_function in the _meta file), so the
narrator's role ("I") is known: 'Reported by: Captain; Pilot Not Flying.' Reports without that field stay as they are.
ASRS only (the benchmark stories have no such field).   Usage: python asrs_add_reporter.py  ->  asrs_nmac_{ifr,vfr}_v2.json"""
import json
for g in ("ifr", "vfr"):
    texts = json.load(open(f"asrs_nmac_{g}_v1.json")); meta = {m["id"]: m for m in json.load(open(f"asrs_nmac_{g}_v1_meta.json"))}
    out = []
    for t in texts:
        r = (meta.get(t["id"]) or {}).get("reporter_function")
        out.append({**t, "text": (f"Reported by: {r}.\n\n" if r else "") + t["text"]})
    json.dump(out, open(f"asrs_nmac_{g}_v2.json", "w"), indent=1)
    print(g, len(out), "reports,", sum(1 for t in texts if (meta.get(t["id"]) or {}).get("reporter_function")), "with the reporter line")
