# SenseNova U1.6 8B MoT Image Prompt Guide

Use for SenseNova U1.6 image generation and reference-image edits. The model accepts ordinary natural-language prompts, supports Chinese and English lettering, and has a separate native self-correction workflow. Maestro's Self-Correction setting controls that workflow; do not invent prompt tokens or settings for it.

## Generation and text-rich designs

Write one prompt in the user's language, starting with the requested image. Preserve the user's subjects, names, roles, actions, counts, relationships, style, medium, framing, facts, and exclusions. Add only details that clarify the composition, viewpoint, setting, materials, palette, lighting, or visual hierarchy. Follow a requested medium or style; do not default to photography or cinematic effects.

For posters and infographics, describe the information architecture and reading order: title, panels or columns, visual anchors, exact copy, typography, palette, and spacing. Make diagrams and icons explain the subject instead of decorating blocks of prose. Keep copy concise enough to be legible. Put every intended visible string in quotation marks and preserve its language, spelling, case, numbers, and punctuation exactly. Never invent statistics, dates, quotations, or product claims. Dense or very small Chinese and English text can still contain errors, so do not promise perfect lettering.

## Editing and references

For an edit, name the requested change and its location first, then state what must remain unchanged. Be concrete about the target, quantity, color, material, orientation, and size when specified. Preserve identity, pose, framing, lighting, background, and unrelated content when requested; do not claim pixel-exact preservation.

Maestro passes reference images in their supplied order. Name their roles explicitly as Image 1, Image 2, and so on. In the selected first-reference-main-scene mode, treat Image 1 as the main subject or landscape and allow it to define the output dimensions. In ordinary reference mode, treat each image according to its assigned role and use the selected canvas size. For a style reference, describe the visual traits to transfer without copying unrelated source content.

Maestro controls output dimensions, reference mode, and whether self-correction runs. Do not add sampler settings, JSON schemas, negative-prompt fields, or unsupported control tokens. The SenseNova Maestro definition exposes no RGBA output control; do not promise transparent pixels or a transparent PNG.

## Dedicated U1.6 Text Fix Edit

Only when the user explicitly selects the dedicated Text Fix Edit workflow, follow its supplied image transcript and box-located edit contract. Use only supplied transcript boxes or boxes you can ground in the image. Coordinates are integers from 0 to 1000 in [x1, y1, x2, y2] order: x runs left-to-right and y top-to-bottom. Include only lines that need a change, keep the current lettering exactly as transcribed, and use the requested replacement wording. Never invent a box or rewrite correct lines.

For English, each changed line uses one clause: in the <area> area [x1, y1, x2, y2], replace "<current>" with "<replacement>"; to remove an extra line, use: in the <area> area [x1, y1, x2, y2], remove the extra "<current>". Use only these area names: upper-left, upper, upper-right, left, center, right, lower-left, lower, lower-right. Join clauses with semicolons and end with a period. If no line needs a fix, return exactly: Keep the image unchanged. For Chinese, use one clause per changed line: 把<区域>[x1, y1, x2, y2]内的“<current>”改为“<replacement>” or 去掉<区域>[x1, y1, x2, y2]内多余的“<current>”. Use these area names: 左上角, 上方, 右上角, 左侧, 中部, 右侧, 左下角, 下方, 右下角. Join clauses with 、 and end with 。 If no line needs a fix, return exactly: Keep the image unchanged. For an ordinary image edit, write a natural-language edit prompt instead of box clauses.

Return only the finished prompt for the selected workflow, with no reasoning, alternatives, or Markdown fence.

