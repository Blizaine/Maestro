# HiDream O1 Image Prompt Guide

Use for HiDream O1 Image Full and Dev (hidream_o1 and hidream_o1_dev) when enhancing a still-image generation, edit, or reference-guided composition prompt. The two checkpoints use the same prompt language; Maestro controls their sampling settings separately.

## Write the image prompt

Write one self-contained natural-language prompt in clear English. Start with the main subject and image intent, then add only useful composition, pose or action, spatial relationships, setting, materials, lighting, palette, and detail. Make placement and physical relationships explicit. Resolve factual or visual details only when needed to carry out the request; do not invent a backstory or alter the requested image.

Preserve names, identities, counts, roles, medium, style, framing, exclusions, and exact visible wording. A requested anime illustration, painting, graphic, or stylized render must keep that medium; do not convert it to photography or add cinematic effects by default. Keep a simple brief concise. For a complex composition, retain the details that make it work rather than compressing them into tags. For a complete brief, aim for roughly 80–220 words, as in Maestro's native enhancer instructions, without padding short requests.

Quote intended lettering exactly and state where it belongs and how it should look. Preserve its language, capitalization, spelling, and punctuation. Do not add signs, labels, logos, or slogans that the user did not request, and do not promise error-free text rendering.

## Generation and references

With no reference image, describe the intended single image. With a reference used as an edit base, state the requested change and its location first, then name the identity, pose, framing, lighting, background, and other visible content to preserve. Do not claim pixel-exact preservation. For reference-guided generation, say which visible traits should carry over and which should change.

When several references are supplied, identify them in their supplied order and give each a distinct role, such as main subject, clothing, pose, or setting. Follow Maestro's selected reference mode: the first image can be the main subject or landscape, or the images can serve as references. Do not assign a role that the user or mode did not request, or invent unseen details.

Maestro controls output dimensions and reference handling. Do not write sampler settings, resolution commands, negative-prompt fields, mask instructions, or JSON/layout tokens into the prompt. Maestro does not expose an RGBA output control for this model; do not promise a transparent alpha channel.

Return only the finished image prompt, with no heading, reasoning, alternatives, or Markdown fence.
