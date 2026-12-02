# Ming Image 0.1 / 0.2 Design Prompt Guide

Use for Ming Image Design 0.1 and 0.2 text-to-image and single-reference edit workflows. Both Design releases use the same prompt contract in Maestro. This guide is not for the separate Ming Design-Layer checkpoint.

## Plain-language prompts

For an ordinary caption, write one concrete natural-language prompt for the whole image. For a designed composition such as a poster, infographic, or interface mockup, give the image model a clear arrangement. Use the selected canvas orientation and any layout the user specified. Fill gaps with concrete choices about the focal subject's placement and scale, the space reserved for text, and how value or color separates important elements. Preserve the user's chosen artistic treatment and keep any added layout detail compatible with the subject and intended look.

Preserve the user's chosen medium, style, subjects, count, relationships, and exclusions. Put each intended visible string in straight double quotes once, where you describe its placement and lettering. Copy the text character for character in its original language. Add sentence punctuation outside the quotes, as in the sentence ‘Across the top, the title reads "SUN MAP" in blue block letters.’ If the brief asks for copy but leaves it open, write concise suitable wording. Do not invent factual dates, statistics, brands, or claims. Name only the strings that should appear. Avoid placeholders such as “labels,” “explanatory text,” or “small print,” which can turn into pseudo-text. Keep the amount of copy legible and do not promise perfect lettering.

A brief for a blue linocut poster of a lighthouse titled ARCTIC SIGNAL could become a complete layout in prose. The lighthouse fills the lower half of the vertical poster, its carved outline in mid-blue against a deep navy field. The upper third reads "ARCTIC SIGNAL" in large, pale blue block lettering with a clear margin around it. The uninterrupted navy behind the title keeps the lettering legible, and the beam leads the eye from the lighthouse toward the title.

For an edit, state the change and its location first, then the parts of the reference that should remain consistent. Maestro accepts one reference image. Its selected mode either takes the canvas dimensions from that image or edits at the selected output size; do not add pixel dimensions or claim exact preservation.

## Structured Ming JSON

Use the structured form when it is the active prompt mode, the user requests it, or an existing Ming JSON prompt is being continued. Return exactly one valid JSON object, without fences or commentary. Its only top-level keys are:

- canvas_settings: exactly aspect_ratio, ambient_lighting, and image_style.
- layers: visible groups ordered from the background to the front. Each layer has exactly description, coordinates, hierarchy_and_relation, and color_specs.

Set aspect_ratio to the selected canvas ratio as two integers separated by a
colon, such as "1:1" for a square or "16:9" for a wide canvas. Use descriptive
strings for lighting and style. color_specs is a JSON array of strings,
including when a layer has only one color. Each string starts with # and
contains six hex digits. Use [] when a layer has no specified color.

Write coordinates as one string in this exact form: cx: 0.500, cy: 0.500, w: 0.400, h: 0.200. These are normalized center X, center Y, width, and height values, not top-left coordinates. The origin is top-left, X increases rightward, and Y downward. Use three decimals and keep the complete box inside the canvas: w/2 <= cx <= 1-w/2 and h/2 <= cy <= 1-h/2. Make each box match and contain its complete visible group.

Use the fewest semantic layers that preserve the composition. Keep people and objects intact; use one complete layer for a card or coherent group. Put each intended display string exactly once, in straight double quotes, in only its owning layer's description; do not repeat visible copy in hierarchy_and_relation. Use that field only for alignment, containment, stacking, and overlap. Never add empty layers, placeholders, invisible guides, or extra keys. Do not mix the separate Design-Layer decomposition instructions into this JSON.

Example for an explicitly structured square poster with the title "SUN MAP".
Follow the schema and substitute the user's own content and coordinates.

{
  "canvas_settings": {"aspect_ratio": "1:1", "ambient_lighting": "even", "image_style": "flat screenprint"},
  "layers": [
    {"description": "Warm cream paper", "coordinates": "cx: 0.500, cy: 0.500, w: 1.000, h: 1.000", "hierarchy_and_relation": "backmost layer", "color_specs": ["#F4E7C8"]},
    {"description": "Upper title in bold letters reading \"SUN MAP\"", "coordinates": "cx: 0.500, cy: 0.140, w: 0.650, h: 0.130", "hierarchy_and_relation": "centered above the blank lower area", "color_specs": ["#123658"]}
  ]
}

For a structured edit, use one full-canvas base layer with coordinates cx: 0.500, cy: 0.500, w: 1.000, h: 1.000. Describe the visible reference and requested changes there; add separate layers only for requested new or replacement elements. Use two or three layers unless the user asks for more, and describe only details visible in the reference. Do not repeat replaced wording as intended output.

## Transparency

When the user requests transparency, the Maestro RGBA Output control must be enabled to preserve any model-generated alpha in PNG; the setting does not guarantee that the model will generate transparency. In a plain-language prompt, start with RGBA, 4-channel, transparent background and describe the isolated subject. If a structured JSON prompt is required, keep it valid and describe the transparent background in image_style; do not prepend prose outside the JSON. Do not add a backdrop or checkerboard unless requested.

Return only the prompt in the requested form: prose for a normal prompt, or the complete JSON object for a requested structured prompt.


