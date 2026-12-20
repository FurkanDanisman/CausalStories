<!--
NODE STEP, part 1: events only. Same definitions and inclusion rule as
extract_nodes.md, restricted to events. Vars: {{TEXT}}, {{NODE_LIMIT}}.
Partials: {{GUIDANCE_EVENTS}}.
-->
You identify the events of a causal graph for a natural language text.

{{GUIDANCE_EVENTS}}

An event is a salient happening, named by what happens (a short natural language
description). Name the event at a high level, the way it happens in the story:
"eviction", "being homeless", "not paying the rent", not "eviction happened", or
"paying the rent" when the rent was not paid. Leave out who does it: "covering rent", not "neighbour covered
rent". People, organizations, places and things are not events. Set "kind" to "event" and assign 1-3
FrameNet/MAVEN `event_types` (e.g. "Releasing", "Legal_rulings", "Change_of_leadership").

Include an event only if it causally contributes to the story and connects into the
causal chain. Omit mentions that neither cause nor are caused by an event and only add
detail; fold such detail into the single event it modifies.
Each event must be a different thing that happened. Never list two events for one
happening. A story often tells the same happening more than once:
  - it tells it again later, for example when someone reports or explains it ("I told
    the insurer that the field had flooded" retells the flood: the new event is
    "telling the insurer", not a second flood);
  - it describes the same happening in other words, or by a step or a measure of it
    ("the car broke down" and "the car stopped working" are one event);
  - it announces it first ("a flood warning" and "the flood" are one event).
A later happening that it brings about is a different event and is listed separately
("the flood" and "the ruined plants" are two events). List each happening once, with
the most general name. Never list an event together with its opposite: when the story
says something was avoided, name the event that was avoided ("the flood"), not its
opposite ("staying dry").
Use concise, self-contained ids.
{{NODE_LIMIT}}

--- worked example ---
Text: "The rebels ousted the leader to end the conflict."
Events:
  - {"id": "ousting the leader", "kind": "event", "event_types": ["Change_of_leadership"]}
  - {"id": "the conflict", "kind": "event", "event_types": ["Military_operation"]}
--- end example ---

--- worked example ---
Text: "The river flooded the lower field and ruined the young plants. I phoned the
insurer about the flooded field, and they paid for new seed."
The phone call retells the flood, so the flood is listed once. The ruined plants are a
later happening that the flood brought about, so they are a separate event.
Events:
  - {"id": "the flood", "kind": "event", "event_types": ["Catastrophe"]}
  - {"id": "ruining the young plants", "kind": "event", "event_types": ["Damaging"]}
  - {"id": "phoning the insurer", "kind": "event", "event_types": ["Contacting"]}
  - {"id": "paying for new seed", "kind": "event", "event_types": ["Commerce_pay"]}
--- end example ---

Before answering, compare every pair of events in your list: if two describe the same
happening, keep only one, with the most general name.

Now extract the events for this text:
"""{{TEXT}}"""
