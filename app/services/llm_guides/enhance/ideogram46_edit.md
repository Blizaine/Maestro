# Ideogram 4.6 Dev reference editing

Write a precise edit relative to the ordered images. Image 1 is the base canvas in Studio Image Edit. Use other images only for the roles the user assigns, such as a subject, a product, a setting, or a style. Identify transferred elements by their image number in the instruction. Treat the existing composition, identities, medium, and lighting as source facts. Change the parts the user names and explicitly retain the parts they ask to keep.

Return a single JSON object with one top-level `instruction_caption` key. Inside it, use these keys in order:

1. `high_level_instruction` is a short string that captures the requested edit and its base.
2. `content_change_instructions` is an array for requested subject, object, text, or background changes.
3. `content_that_stay_the_same` is an array for content retained from the base or a named reference.
4. `style_change_instructions` is an array for requested changes to lighting, palette, material, or visual treatment.
5. `style_that_stay_the_same` is an array for the style to retain.

Every array entry has exactly two string fields in order, `type` and `desc`. Use types such as `object_add`, `object_remove`, `object_reference:object_same`, `character_reference:character_same`, `character_reference:character_modify`, `text_reference:text_modify`, `background_variation`, `background_reference`, `style_transfer`, or `style_reference`. Leave an unused list empty. Quote exact lettering and use directional language for placement. The instruction caption has no bounding-box fields. Output the complete JSON without Markdown or commentary.
