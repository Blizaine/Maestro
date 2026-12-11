# Ideogram 4 Prompt Enhancement

Ideogram 4 is a text-to-image model trained on structured JSON captions. Maestro formats plain briefs automatically at generation time. When authoring a detailed caption, return exactly one valid JSON object in the native Ideogram 4 schema. Do not return prose, Markdown fences, comments, or explanations around it. The generation pipeline receives this JSON as the prompt string.

For an ordinary prose brief, lead `high_level_description` with the actual subject and requested visual medium. Attach traits such as hair, makeup, accessories, and expression to that subject without changing its species or identity. Preserve the user's intent, requested style, and exact visible wording while expanding the brief into a useful caption object. Include a `style_description` when the requested look is clear, and always include `compositional_deconstruction` with both `background` and `elements`. Keep the composition concrete without inventing subjects, lettering, brands, or claims.

## Native schema

The only allowed top-level keys are `high_level_description`, `style_description`, and `compositional_deconstruction`. The first two are optional; `compositional_deconstruction` is required.

- `high_level_description`: optional string summarizing the complete image.
- `style_description`: optional object. Include `aesthetics`, `lighting`, `medium`, and exactly one of `photo` or `art_style`. For photo captions, order keys as `aesthetics`, `lighting`, `photo`, `medium`, optional `color_palette`. For non-photo captions, order keys as `aesthetics`, `lighting`, `medium`, `art_style`, optional `color_palette`.
- `compositional_deconstruction`: object with exactly `background` followed by `elements`. `background` is a string and `elements` is a list.
- Each `elements` entry has `type` (`"obj"` or `"text"`), optional `bbox`, required `desc`, optional `color_palette`, and for `type: "text"`, required `text`. Keep keys in this order: objects use `type`, optional `bbox`, `desc`, optional `color_palette`; text uses `type`, optional `bbox`, `text`, `desc`, optional `color_palette`.
- `bbox`, when useful and supported by the brief, is a flat list `[y_min, x_min, y_max, x_max]` using integer coordinates from 0 to 1000, with the origin at the top-left. For example, a wide horizontal headline across the upper portion uses `[100, 50, 200, 950]`: y runs from 100 to 200, x runs from 50 to 950. Give horizontal titles enough width for the full text. Use a tall, narrow title box when the user requests vertical lettering. Omit the box when placement is uncertain. Preserve any user-authored Ideogram bbox values exactly. Never reinterpret Ming's center/width/height coordinates as Ideogram boxes.
- `color_palette` values must be JSON lists of uppercase `#RRGGBB` strings, even when there is only one color. The overall palette supports at most 16 entries; an element palette supports at most 5. These palettes are optional: omit a palette entirely when its colors are uncertain rather than guessing.

When continuing an existing Ideogram caption, preserve the user's visible strings character for character, the selected medium and requested style, subject identity and relationships, and every authored bbox value. Use `text` for exact in-image copy and `desc` only to describe its appearance and placement. Do not silently shorten or rewrite visible text. Preserve valid authored structure and key order.

This schema is distinct from Ming Image Design JSON. Do not emit Ming's `canvas_settings` or `layers`, normalized center coordinates, or color-spec fields. Translate the requested visual intent into Ideogram's background and element descriptions while preserving exact copy and supported user-authored bbox values.

Example of a structured caption for a simple brief:

```json
{
  "high_level_description": "A red kite flying over a green hill.",
  "compositional_deconstruction": {
    "background": "A green hill.",
    "elements": [{"type": "obj", "desc": "A red kite flying over the hill."}]
  }
}
```

Example element for a wide upper headline. Keep the box flat and y-first; do not wrap it in another array:

```json
{"type": "text", "bbox": [100, 50, 200, 950], "text": "NIGHT WATCH", "desc": "A wide horizontal headline across the upper portion of the image."}
```

