# Maestro v4.3.0

Released December 1, 2026 on Main and Dev. Choose **Update** in Maestro's
Pinokio launcher to get the release.

## Image generation and editing

- **Ideogram 4.0 FP8 (Experimental)** generates posters, typography, and
  layouts from text up to 2048 pixels per side. Maestro structures plain-text
  prompts automatically and supports detailed captions through **Enhance Now**
  or **Enhance on generation**. Model use is subject to the
  [Ideogram Non-Commercial Model Agreement](../app/models/ideogram4/LICENSE-IDEOGRAM-4-NON-COMMERCIAL.txt).
- **Ming Image 0.2 Design 6B** supports structured layouts, text-rich designs,
  and single-image editing. Optional RGBA PNG output retains any alpha the
  model produces.
- **SenseNova U1.6 8B MoT** generates and edits images with official 4-step and
  8-step accelerator profiles. Optional text review saves a downloadable
  critique alongside the generated image.
- **Model-specific prompt guides** cover more image and video families in
  Studio enhancement, Director writing and MCP authoring.

## Upscaling and delivery

- **Kandinsky ImageSR 2.0** offers 2× and 4× enlargement with a Creativity
  control. **Kandinsky Video SR 2.0 (Experimental)** offers 2×, 2.25× and 4×
  with the source soundtrack preserved. Both are available in Studio and
  Media Flow.
- **NVIDIA H.264 and H.265 encoding** use hardware encoding when available and
  fall back to software. Editor can export **ProRes 422 MOV**.
- **Background saving** is available for eligible single-window H3 Frames clips
  under **Settings → System → Output Codecs**. Windows media previews handle
  concurrent builds more reliably.

## Worlds and video

- **ABot-World Iris (Experimental)** starts from a scene description and
  image, with optional character views. Queue movement or text events, capture
  frames, save world state, or record the silent 16 fps clip chain.
- **LingBot-Map 2 (Experimental)** reconstructs scenes from at least eight
  overlapping views of a static scene supplied as ordered photos or video. It
  exports a Gaussian splat, point cloud and camera poses at relative scale.
  It requires 16 GiB RAM, 8 GiB VRAM and acceptance of the model's non-commercial
  terms.
- **MAGI-2 Preview (Experimental)** adds fixed 10-second audio-video clips
  from text or a start image in Video Frames. Its isolated runtime requires
  at least 96 GiB of system RAM, 8 GiB VRAM, and separate model downloads.

## H3, Director, and setup

- **H3 Fused Self Refiner** is optional in Frames and References. **Sol3**
  attention is available to compatible H3 configurations, and **SparseGP** adds
  a FlashVSR attention option. Compatible unchanged LoRA weights can be reused
  between jobs when memory permits.
- **Director** keeps individual clips from supported seamless renders so you
  can retake one clip and rejoin at the requested duration. This release also
  improves long-song planning recovery, H3 speaker binding, and HyperFlow
  sampling in Director.
- **Local writers** add Bonsai 2.5 27B Q2 and Inkling 2 Mini. Maestro preserves
  saved hosted provider settings, and OpenAI model discovery supports its
  standard endpoint.
- **Queue and downloads** show prompts and available thumbnails, refresh active
  previews on return to Studio, and resume interrupted CivitAI checkpoint
  downloads after verifying the remote file. Settings can clear Maestro's
  Triton cache while the workstation is idle.

[Full changelog](../CHANGELOG.md#430--2026-12-01) · [Update history](UPDATE_HISTORY.md)
