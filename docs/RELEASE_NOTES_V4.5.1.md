# Maestro v4.5.1

Available on **Main and Dev**. Choose **Update** in Maestro's Pinokio launcher.

## Import video and audio from links

Use the link button next to supported media inputs. Maestro can inspect direct
media URLs and eligible public links from YouTube, X, Vimeo and Instagram Reels.

- Scrub and preview a range on the filmstrip. Drag the trim handles, zoom
  in, or enter exact in and out times. Import the trim or keep the full clip.
  Choose video and audio, video only, or audio only where supported.
- Save video at the source resolution or choose a smaller resolution for a
  reference or control input.
- Use the 3- and 5-second shortcuts and save a clip straight to Character
  Library. You can also use the clip's audio as the character's voice reference.
  Apply the saved character to a supported reference slot directly from the
  import dialog, including replacing the current reference.

## Qwen4 local writers

Under **Settings → Integrations → LLM Model**, choose an experimental local
Qwen4 35B A3B writer for Director or Studio Prompt Enhancer.

- Kitani's Uncensored GGUF has a tuned 32K profile for 24 GB GPUs.
- WanGP Auto and Low VRAM offer 64K context. The 8–12 GB path uses CPU experts
  to reduce GPU memory pressure. Auto can use DFlash2 on compatible hardware.

The profiles download their required assets on first use. See the
[local LLM guide](LLM-runtime.md) for hardware and disk requirements.

## Gallery audio visualization

The Gallery's audio player shows a spectrum that moves with playback for
music, speech and sound effects.

## Ideogram 4.6 Dev FP8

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

## Studio Image Edit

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
- Apply a material change across a broad selection. Type **Remove** to
  target several selected objects in one render.

## H3 References prompt enhancement

Maestro preserves the original spoken lines, speaker ownership and audio
settings through enhancement. Names shared by multiple characters require an
unambiguous cue. Incomplete drafts can recover from the source prompt while
keeping the original dialogue and reference assignments.

## Director Music Video

- **Singer count** defaults to Auto. Set a known count for a duet or group to
  help Director tell singers apart.
- H3 uses character portraits to anchor appearance and scene photos to anchor
  the venue and lighting across cuts.
- Style and prop descriptions stay in the brief as context while authored
  actions remain part of shot validation. [Issue #266](https://github.com/Blizaine/Maestro/issues/266)
- LTX-2.5 preserves the original soundtrack cuts during review and renders
  enough frames for each clip. A recovered four-shot project on the RTX 4090
  produced a 572-frame export with the full soundtrack. [Issue #265](https://github.com/Blizaine/Maestro/issues/265)

## Optional GGUF CUDA kernels

- Update the optional GGUF CUDA kernels to 1.0.34 with four verified SHA-256 pins.
  GPU-tested on Windows with CUDA 12.8 and CUDA 13.0.

[Full changelog](../CHANGELOG.md#451--2026-12-09) · [Update history](UPDATE_HISTORY.md)
