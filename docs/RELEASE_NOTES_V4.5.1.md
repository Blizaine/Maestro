# Maestro v4.5.1

Available on **Main and Dev**. Choose **Update** in Maestro's Pinokio launcher.

This release carries forward the full v4.5.0 notes below, including their v4.4.0 recap.

## Changes in v4.5.1

### Ideogram 4.6 editing

- Apply a material change across a broad selection.
- Use short Remove commands to target multiple separately selected objects in one render.

### Optional GGUF CUDA kernels

- Update the optional GGUF CUDA kernels to 1.0.34 with four verified SHA-256 pins.
  GPU-tested on Windows with CUDA 12.8 and CUDA 13.0.

## Features carried forward from v4.5.0

### Ideogram 4.6 Dev FP8

Generate images locally or edit a source image with text instructions. Choose
1K, 2K, or 4K presets and use up to ten ordered image references. Use **Layout**
to position and resize text and object regions and build an editable structured
caption.

Grant access to the gated model on Hugging Face, then connect that account in
**Pinokio Settings → Logins → Hugging Face**. Maestro uses the saved sign-in
and downloads the pinned bundle when you first select **Generate** or
**Apply Edit**. A manual download is also available in Models settings. The
weights are covered by Ideogram's non-commercial model agreement.
[Model access and terms](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8)

### Studio Image Edit

Open an image from the Gallery with **Edit Image**. The sidecar toggles the
canvas, and the phone layout keeps the drawing tools and **Clear mask** in one
bottom toolbar.

- Tap a detail to select it. Tap it again to remove it, or tap another detail
  to add to the mask. Double-tap for an enclosing subject when SAM 3.1 finds one.
- Drag with Object Select to brush into the mask. Add or exclude points to
  refine an outline, or use the brush, rectangle and eraser directly.
- Use **Describe edit** to open the prompt on mobile. A finished edit becomes
  the active canvas with a fresh mask for the next edit. Use **Before/After**
  to compare it with the preceding version or choose a version from history.
- Reloading opens Image Edit with an empty source slot. Reopen a saved edit
  from the Gallery.
- Local edits match the source canvas and preserve pixels outside the mask.
  Maestro adds the masked region's location to plain-language instructions
  for Ideogram and reports when the selected area comes back unchanged.

### H3 References prompt enhancement

Maestro preserves the original spoken lines, speaker ownership and audio
settings through enhancement. Names shared by multiple characters require an
unambiguous cue. Incomplete drafts can recover from the source prompt while
keeping the original dialogue and reference assignments.

### Features carried forward from v4.4.0

- Import direct media URLs and eligible public YouTube, X, Vimeo and Instagram
  Reel links into supported media inputs. Preview and trim clips with a filmstrip,
  choose the saved resolution, extract audio or import the full clip.
- Save short video trims as characters with optional voice references. The
  v4.4.0 follow-up can apply a saved character directly to a supported reference
  slot, including replacing the existing reference in place.
- Play Gallery audio with a spectrum that moves with playback.
- Use the experimental Qwen4 35B A3B local writers in Studio and Director.
  Options include Kitani's GGUF and WanGP Auto and Low VRAM profiles.
- Give Director a singer count when you know it. The Music Video workflow
  uses character portraits for identity and scene references for location,
  preserves authored actions in shot plans, and keeps LTX-2.5 soundtrack cuts
  aligned through review and rendering.

[v4.4.0 release notes](RELEASE_NOTES_V4.4.0.md) · [Full changelog](../CHANGELOG.md#451--2026-12-09) · [Update history](UPDATE_HISTORY.md)
