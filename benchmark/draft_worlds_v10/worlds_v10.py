"""DRAFT (Furkan, 2026-12-28, co-author comments): the v9 worlds with three more arrows,
  PROTAGONIST -> a fight with my partner, PROTAGONIST -> breakup, loneliness -> therapy.
worlds_random.py is patched in memory only. Therapy keeps its v9 number (0.40), now as the chance of therapy given
loneliness; no therapy without loneliness."""
import os, sys
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, B)
import worlds_random as R
mh, ad = R.WORLDS["mental_health"], R.WORLDS["addiction"]
_p = mh["root"].pop("therapy"); _m = mh["mech"]
mh["mech"] = {"social support": _m["social support"], "loneliness": _m["loneliness"], "therapy": ({"loneliness": _p}, {}), "depression": _m["depression"]}
mh["narrator_acts"] = mh["narrator_acts"] + ["breakup"]
ad["narrator_acts"] = ad["narrator_acts"] + ["a fight with my partner"]


# Furkan, 2026-12-28 (co-author comment): the name says that the meetings were a habit from before the craving
AA_OLD, AA = "going to AA meetings", "regularly attending AA meetings"
ad["root"] = {AA if k == AA_OLD else k: v for k, v in ad["root"].items()}
ad["narrator_acts"] = [AA if k == AA_OLD else k for k in ad["narrator_acts"]]
ad["mech"] = {v: (en, {AA if k == AA_OLD else k: q for k, q in bl.items()}) for v, (en, bl) in ad["mech"].items()}
for _d in (R.ACTOR, R.SAY, R.SAY_NOT, R.OPPOSITE):
    _d[AA] = _d.pop(AA_OLD).replace("going to AA", "regularly attending AA")

# Furkan, 2026-12-28 (co-author comment): whether the robber is in the lineup at all, with ROBBER -> absent. Absent
# in 30% of the lineups (Furkan; the warning stays at 50%); the absence leads to picking the wrong man with chance 0.5
# (as the covered face does).
ey = R.WORLDS["eyewitness"]; ABSENT = "the robber being absent from the lineup"
ey["root"][ABSENT] = 0.3; ey["actors"][ABSENT] = "ROBBER"; R.ACTOR[ABSENT] = "ROBBER"
ey["mech"]["picking the wrong man"][0][ABSENT] = 0.5

# Furkan, 2026-12-29 (after Erivan's check): the storyteller agrees to look at the photo, PROTAGONIST -> being shown
# one photo; and the storyteller is a node of every story, with arrows only to events they carry out.
PHOTO = "being shown one photo"
ey["narrator_acts"] = [PHOTO] + ey["narrator_acts"]


def truth(w, x, old_nodes):
    """The story's true graph in the new world: the nodes the v9 story tells (some were trimmed by hand to what the text
    says), plus the storyteller, and every world arrow between two told nodes. The storyteller has arrows only if they
    carried out a told event (now also the breakup, the fight and looking at the photo); a photo that was never shown
    has no arrow from them."""
    told = dict(old_nodes)
    acted = any(told.get(v) == 1 for v in R.WORLDS[w]["narrator_acts"])
    told["PROTAGONIST"] = 1
    root, mech = R.graph(w)
    blocked = {v for v, req in R.WORLDS[w].get("requires", {}).items() if not all(x[r] for r in req)}
    return told, [(u, v, "carries out" if u.isupper() else "enables") for v, (en, bl) in mech.items() for u in en
                  if u in told and v in told and v not in blocked
                  and (u != "PROTAGONIST" or (acted and (v != PHOTO or told[v] == 1)))] + \
                 [(u, v, "blocks") for v, (en, bl) in mech.items() for u in bl if u in told and v in told]
