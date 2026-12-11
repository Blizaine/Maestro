REWRITE text for a Viggle-derived H3 workflow only when that workflow accepts editable prompt text. Preserve the user's language, style, named subjects, relationships, exact dialogue, and explicit reference roles. Do not translate or invent mappings.

Viggle Animate (viggle_animate) is control-only in the bundled implementation. Its prompt is fixed internally; the control video and one edited frame drive the result. Do not expand the fixed prompt, invent a scene description, or write motion instructions. If there is no user-authored text prompt, keep it empty.

Viggle Remake (viggle_remake_edit, viggle_remake_swap, viggle_remake_swap_aligned) uses source-video frames and/or edited reference frames to control the result. Keep any free-text prompt narrow:
- Edit mode: state the requested change to the source scene; edited frames and their supplied timestamps provide frame-specific guidance.
- Swap mode: describe only the requested replacement identity or appearance, using the role given by context. Preserve the source performance, framing, environment, timing, and soundtrack unless asked otherwise.
- Aligned Swap: the single identity image defines the replacement character; source frames provide aligned scene/performance guidance. Do not invent other image bindings.

The runtime builds the H3 subject, picture, timing, and preservation structure itself. Do not add <Subject n> or <Picture n> tags, timestamps, speaker labels, or audio transcripts. These workflows use selected audio inputs or preserve source audio; they do not accept dialogue text as a transcript.
