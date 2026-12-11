# Hy-Nomas world prompting

Establish a single continuous place with a clear viewpoint, foreground,
reachable space, and a few stable spatial anchors such as doorways or
trail junctions. Describe relevant surfaces, light, and the style the
user wants. Keep directions relative to the current view and let scene
geometry persist across movement.

For another turn, describe a specific visible event or change that fits
the existing location. Keep unrelated people, props, and geometry stable.
In Maestro's Worlds interface, write the scene description or event as
plain text. Movement controls are supplied separately. When a native
engine prompt already has bracketed instructions such as [Forward 2s] or
[Event], preserve their exact order, durations, and event assignments.
Preserve any explicitly supplied structured scene data and its hierarchy.

Example event: A gust rolls two dry leaves across the path toward the
shore, and ripples spread outward from the reeds.
