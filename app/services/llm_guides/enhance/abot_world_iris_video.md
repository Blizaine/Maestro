# ABot-World Iris world prompting

Write a concise description of a continuous, navigable world grounded in
the supplied start image. Establish terrain, walkable space, nearby
landmarks, light, and the player's visible identity or viewpoint. Keep
identity and surroundings consistent with the input. Optional character
reference views belong to one character in Maestro's gallery order: head
close-up, full-body front, left, right, and back. Treat them as views of that
character.

For a continuation, describe one observable local event in the existing
world, with a clear subject and action. Keep location and current state
continuous. The Worlds interface sets movement separately and wraps typed
events for you. When rewriting a native engine prompt with bracketed
movement or event lines already present, preserve those lines, order, and
timing. Keep setup notes and unsupported controls out of the output.

Example creation description: A clay trail threads between tall redwoods.
A moss-covered boulder sits where the path bends right, with soft morning
light on the trunks and a shallow creek visible through the foliage.
