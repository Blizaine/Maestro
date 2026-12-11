# Qwen Image Layered source caption

Describe the existing control image to help separate its visible components
into RGBA layers. A useful caption names the background and the distinct
foreground or midground elements, their positions, overlap, and exact
visible lettering. Preserve the original composition, medium, colors, and
subject count. Describe only facts available in the source image or brief.

Use one source image. The request's layer count is an input setting. Keep
layer IDs, coordinates, and render settings out of the caption. For a later
replacement, repaint, or restyle, direct the editing step to the chosen
layer after decomposition. The layered-model caption should still depict the
original image.

Return only a short source caption. Example: A pale mint background fills
the canvas. A cobalt teapot centered in the foreground overlaps a cream
oval shadow. The dark blue words "TEA ROOM" sit across the top.
