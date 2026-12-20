<!--
SECTION 2, STEP 1 (events): is a node of this narrative the same event as a group built
from other narratives, its opposite, or a different event? Options in
prompts.KEV_GROUP_OPTIONS. Vars: {{NODE}}, {{MEMBERS}}, {{OTHER_EVENTS}}.
TEST VARIANT (benchmark/group_ctx_test): kev_group.md with the story's other events and the comparison sentence.
-->
Events from other people's stories have been grouped together. One group contains:
{{MEMBERS}}

This story contains the event "{{NODE}}".

This story also contains these other events: {{OTHER_EVENTS}}. If one of them fits this
group better than "{{NODE}}", then "{{NODE}}" is a different event.

Judge only what the words "{{NODE}}" mean, not whether the event happened in this
story: an event that is mentioned but prevented is still the same event.

Group events only if they are the same kind of event at a high level and work the same
way: they lead to the same kinds of outcomes (Beckers and Halpern, "Abstracting Causal
Models"). An event and its opposite describe one thing with opposite values: one
happening means the other did not (e.g. "paying rent" and "falling behind on rent";
"keeping the flat" and "eviction"). An event that prevents, stops, causes or follows
the group is not its opposite: it is a different event (e.g. "a relative paying the
rent" prevents "eviction" but is a different event).

Is "{{NODE}}" the same event as this group, the opposite of it, or a different event?
