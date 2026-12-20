"""Prompt builders — thin renderers over the .md files in prompt_templates/.

Every prompt lives in an editable markdown file. Editing a .md file changes the
prompt the pipeline sends on the very next run: templates are read from disk on
each call (no caching), and HTML comments (<!-- ... -->) are stripped so you can
annotate the files freely.

Template syntax:
  {{VAR}}            runtime value passed by the pipeline (e.g. {{TEXT}})
  {{GUIDANCE_EVENTS}} auto-injected partial  <- guidance_events.md
"""

from __future__ import annotations

import os
import re
from pathlib import Path

TEMPLATE_DIR = Path(__file__).parent / "prompt_templates"
_PARTIALS = {"GUIDANCE_EVENTS": "guidance_events.md"}
_COMMENT = re.compile(r"<!--.*?-->\s*", re.DOTALL)


def _load(name: str) -> str:
    # A/B experiments: PROMPT_TEMPLATE_DIR overrides individual templates; any file
    # absent there falls back to the baseline dir (so a variant need only ship the
    # files it changes, and eval prompts align/judge stay on baseline).
    override = os.environ.get("PROMPT_TEMPLATE_DIR")
    path = Path(override) / name if override and (Path(override) / name).exists() else TEMPLATE_DIR / name
    return _COMMENT.sub("", path.read_text()).strip()


def render(template_file: str, **vars: str) -> str:
    text = _load(template_file)
    for key, fname in _PARTIALS.items():
        token = "{{" + key + "}}"
        if token in text:
            text = text.replace(token, _load(fname))
    for k, v in vars.items():
        text = text.replace("{{" + k + "}}", v)
    return text


def _listing(node_ids: list[str]) -> str:
    return "\n".join(f"  - {nid}" for nid in node_ids)


# Kev choice options for kev_arrow.md; descriptions follow extract_edges.md.
KEV_ARROW_OPTIONS = {
    "enables": 'the first node directly makes the second happen, start, continue, or become more likely, not only through another listed node',
    "blocks": 'the first node directly makes the second stop, or prevents it / makes it less likely, not only through another listed node',
    "none": 'the text does not justify a direct causal arrow from the first node to the second, or the first node affects the second only through another listed node',
}


def extract_events_prompt(text: str, max_nodes: int | None = None) -> str:
    limit = (f"Return at most {max_nodes} events: the {max_nodes} most important for "
             f"the causal chain." if max_nodes else "")
    return render("extract_events.md", TEXT=text, NODE_LIMIT=limit)


def extract_participants_prompt(text: str) -> str:
    return render("extract_participants.md", TEXT=text)


# Kev choice options for kev_implied.md (Section 2, Step 4).
KEV_IMPLIED_OPTIONS = {
    "happened": "the text states or implies that it happened",
    "not happened": "the text states or implies that it did not happen",
    "cannot tell": "the text does not say whether it happened",
}


def kev_happened_question(node: str) -> dict:
    return {"type": "choice", "criteria": KEV_IMPLIED_OPTIONS,
            "instructions": render("kev_happened.md", NODE=node)}


def kev_implied_question(concept: str) -> dict:
    return {"type": "choice", "criteria": KEV_IMPLIED_OPTIONS,
            "instructions": render("kev_implied.md", CONCEPT=concept)}


# Kev choice options for kev_influence.md (event -> participant); positive is drawn like
# enables (green), negative like blocks (red).
KEV_INFLUENCE_OPTIONS = {
    "positive": "the event helps the participant or makes things better for them",
    "negative": "the event harms the participant or makes things worse for them",
    "none": "the text does not say the event influences the participant",
}


def kev_influence_question(head: str, tail: str, node_ids: list[str]) -> dict:
    return {"type": "choice", "criteria": KEV_INFLUENCE_OPTIONS,
            "instructions": render("kev_influence.md", HEAD=head, TAIL=tail, NODE_LIST=_listing(node_ids))}


def kev_arrow_question(head: str, tail: str, node_ids: list[str]) -> dict:
    return {"type": "choice", "criteria": KEV_ARROW_OPTIONS,
            "instructions": render("kev_arrow.md", HEAD=head, TAIL=tail, NODE_LIST=_listing(node_ids))}


# Kev choice options for kev_group.md / kev_group_participant.md (Section 2, Step 1).
KEV_GROUP_OPTIONS = {
    "same": "the event is the same kind of event as the group",
    "opposite": "the event is the same event as the group stated the other way round (e.g. 'the car working' / 'the car breaking down'), not an event that prevents the group's event or is prevented by it",
    "different": "the event is a different event from the group",
}
KEV_GROUP_P_OPTIONS = {
    "same": "the participant plays the same role as the group",
    "different": "the participant plays a different role from the group",
}


def kev_group_question(node: str, members: list[str], kind: str, others: list[str] | None = None) -> dict:
    """others: the story's other nodes of the same kind, shown with the sentence that a better-fitting one takes the
    group."""
    listing = "\n".join(f'  - "{m}"' for m in members)
    what = "participant" if kind == "participant" else "event"
    para = (f"\nThis story also contains these other {what}s: " + ", ".join(f'"{o}"' for o in others) +
            f'. If one of them fits this\ngroup better than "{node}", then "{node}" is a different {what}.\n') if others else ""
    if kind == "participant":
        return {"type": "choice", "criteria": KEV_GROUP_P_OPTIONS,
                "instructions": render("kev_group_participant.md", NODE=node, MEMBERS=listing, OTHERS=para)}
    return {"type": "choice", "criteria": KEV_GROUP_OPTIONS,
            "instructions": render("kev_group.md", NODE=node, MEMBERS=listing, OTHERS=para)}


def kev_group_tie_question(node: str, groups: list[list[str]], signs: list[int] | None = None, kind: str = "event") -> dict:
    """A node tied between several groups: which one? One option per group, shown by its most frequent members; a
    group the node answered "opposite" to (sign -1) is shown as its opposite. Participants: kev_group_tie_participant.md
    (worded like the participant question; participants have no opposite)."""
    from collections import Counter
    show = lambda ms: ", ".join(f'"{n}"' for n, _ in Counter(ms).most_common(6))
    signs = signs or [1] * len(groups)
    if kind == "participant":
        return {"type": "choice",
                "criteria": {f"group {i + 1}": f"the group of participants like {show(ms)}" for i, ms in enumerate(groups)},
                "instructions": render("kev_group_tie_participant.md", NODE=node)}
    pre = lambda s: "the opposite of the events like" if s < 0 else "the group of events like"
    return {"type": "choice",
            "criteria": {f"group {i + 1}": f"{pre(s)} {show(ms)}" for i, (ms, s) in enumerate(zip(groups, signs))},
            "instructions": render("kev_group_tie.md", NODE=node)}


def kev_group_choice_question(node: str, views: list[tuple[list[str], list[str]]], kind: str) -> dict:
    """Choice form of Step 1 (merge_choice.py): one option per candidate group, shown by its representative "same"
    wordings and, for events, its representative opposite wordings ("stated the other way round"); and "none"."""
    q = lambda ws: ", ".join(f'"{w}"' for w in ws)
    what = "participants" if kind == "participant" else "events"
    crit = {f"group {i + 1}": f"the {what} like {q(same)}" + (f"; stated the other way round: {q(opp)}" if opp else "")
            for i, (same, opp) in enumerate(views)}
    crit["none"] = "none of these groups"
    return {"type": "choice", "criteria": crit,
            "instructions": render("kev_group_choice_participant.md" if kind == "participant" else "kev_group_choice.md",
                                   NODE=node)}


# Naming guidance for merge_concepts.md, by node kind.
MERGE_NAMING = {
    "event": "Name each concept by its meaning, as a short general phrase "
             "(e.g. \"the frost killed the seedlings\", \"the crop failed\" and \"the harvest was lost\" -> \"crop failure\").",
    "participant": "Name each concept by the participant's role in the story, not by who they are. "
                   "The person the events happen to (e.g. \"I\", \"the narrator\", \"she\") is "
                   "\"PROTAGONIST\". Other participants get a role name in capitals (e.g. "
                   "\"NEIGHBOUR\", \"LANDLORD\", \"SUPPLIER\").",
}


def name_groups_prompt(kind: str, groups: str) -> str:
    return render("name_groups.md", KIND="events" if kind == "event" else "participants",
                  NAMING=MERGE_NAMING[kind], GROUPS=groups)


