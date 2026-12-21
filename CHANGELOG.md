# Maestro Changelog

All notable changes to Maestro are documented here. The upstream WanGP
pipeline's own history lives in [app/docs/CHANGELOG.md](app/docs/CHANGELOG.md).

## [4.6.1] — 2026-12-21

[Full v4.6.1 release notes](docs/RELEASE_NOTES_V4.6.1.md)

- Fixed Windows ACE Music Flash installation with the repackaged CLI and Pinokio's managed Python settings. Verified existing CLI installations can keep their cached models. ([#276](https://github.com/Blizaine/Maestro/issues/276))
- Fixed Director Rejoin and H3 reference video extraction on FFmpeg builds that removed `-vsync`. A failed rejoin preserves the previous export. ([#283](https://github.com/Blizaine/Maestro/issues/283))
- Director retains unchanged facts when a character steps off camera and restores the PTD sampling settings when resuming or retrying a clip. ([#279](https://github.com/Blizaine/Maestro/issues/279), [#251](https://github.com/Blizaine/Maestro/issues/251))
- Fixed pi-H3 DWD loading when the base checkpoint and the trained head supply different weight formats for the same layers. ([#277](https://github.com/Blizaine/Maestro/issues/277))
- Fixed ACE-Step key and language fields, Face Refiner crop seams, the distilled H3 4B text encoder, and speech model settings and loading. Thanks to [@glenndav](https://github.com/glenndav) for [#284](https://github.com/Blizaine/Maestro/pull/284), [#280](https://github.com/Blizaine/Maestro/pull/280), [#282](https://github.com/Blizaine/Maestro/pull/282) and [#173](https://github.com/Blizaine/Maestro/pull/173).

## [4.6.0] — 2026-12-14

[Full v4.6.0 release notes](docs/RELEASE_NOTES_V4.6.0.md)

### Storage and reliability

- Preview the space a deletion will free and which other models would lose
  required files. Shared checkpoints require explicit confirmation. Show ACE
  Music weights in Storage and keep its runtime, settings and songs intact.
- Repair out-of-range visual timing in Director music videos, respect
  single-take requests and distinguish repeated story actions from early cuts.
- Route imported H3 models by architecture in Studio, Director and MCP. Improve
  speaker attribution and remote structured planning. Send actual images to
  supported vision writers and explain when a text-only writer cannot use them.
- Preserve FLUX.2 NVFP4 scales and HiDream O1 compile caches. Handle a gallery
  reader holding the original video open during Media Flow finishing on Windows.
- Refresh pinned Linux WGP checksums. Keep optional wheel failures from
  interrupting the UI build. Improve Windows policy diagnostics and Agent
  Access startup on Linux.

### Music

- Add experimental ACE Music V1 Flash for local vocals and instrumentals in
  Studio and Director on Windows x64 with an NVIDIA GPU. Include first-use
  setup and dedicated songwriting guides.
- Stream playable audio during generation. Studio's Keep take saves the
  portion already rendered.
- Reuse a healthy ACE worker between songs. Release it on a GPU model switch
  or manual unload and discard per-song scratch files after saving.
- Give MCP agents ACE-specific authoring guidance and validate captions,
  lyrics, instrumental requests and duration before submission.

### Images, video and writing

- Add experimental Ideogram 4.6 Dev INT8 for generation, multiple reference
  images and masked edits. Preserve text conditioning with unpadded prompts
  and reduce peak memory during large image decoding.
- Add opt-in CodecOPSD compression to H3 Full References. Preserve audio
  conditioning and restore compatible compression settings from saved clips.
- Update the WanGP Qwen4 worker and CUDA-specific kernels for long-context
  processing. Use a compatible execution path on older Triton builds.
- Match the Soundtrack and Control video tiles to Start / end frame in
  Frames. Keep each URL import button inside its tile on narrow screens.

## [4.5.1] — 2026-12-09

Public Main and Dev release. [Full v4.5.1 release notes](docs/RELEASE_NOTES_V4.5.1.md)

### Media import and Gallery

- Import eligible public YouTube, X, Vimeo and Instagram Reel links or direct
  audio and video URLs. Use the link button beside media inputs in Studio,
  Director, Editor, Character Library, Media Flow and supported workflow inputs.
- Preview a selected range, import a trim or the full clip, and choose whether
  to keep video, extract audio or save at a smaller resolution.
- Save a video trim to Character Library with optional embedded audio as its
  voice reference. Use the 3- and 5-second shortcuts for short references.
- Play gallery audio with a spectrum that responds to playback.
- Scrub imported videos on a filmstrip, drag the trim handles, zoom into the
  selection, and use the exact in and out time fields when needed.
- Apply a saved character to a supported References slot directly from the
  import dialog, including replacing an existing reference in place.

### Qwen4 local writing

- Add experimental Qwen4 35B A3B local text writers for Studio enhancement and
  Director planning. Choose Kitani's Uncensored GGUF or the WanGP Auto and
  Low VRAM profiles. WanGP uses a 64K context, CPU experts on 8–12 GB GPUs
  and DFlash2 in Auto on compatible hardware.

### Director Music Video

- Add an optional singer count for music-video analysis. Auto stays the default.
  Keep portrait identities and scene-photo location details separate in H3 shots.
- Keep style descriptions and static props out of required music-video story
  events, while preserving authored actions. [Issue #266](https://github.com/Blizaine/Maestro/issues/266)
- Preserve the exact soundtrack cuts through LTX-2.5 prompt review and
  rendering. Recover saved reviews that retain the original cut lengths.
  [Issue #265](https://github.com/Blizaine/Maestro/issues/265)

### Image generation and editing

- Add Ideogram 4.6 Dev FP8 local generation and ordered-reference editing, with
  1K, 2K and 4K presets and a visual Layout composer for text and object regions.
- Open Image Edit from the Gallery and toggle the canvas from the sidecar. Use
  local SAM 3.1 to select individual details, expand to an enclosing subject
  with a double-tap, and combine or refine regions with points and brush strokes.
- Continue editing directly on each finished result with a fresh mask and
  Before/After comparison to the previous version. Reloading clears the active
  source so you can start a new edit or reopen a saved one from the Gallery.
- Give Ideogram the selected region's location for plain-language edits and
  flag unchanged results. Preserve the source canvas and pixels outside the
  region. Put Clear mask on the main mobile toolbar.
- Apply material changes across broad selections and use a short **Remove**
  prompt to target several selected objects in one render.

### Setup and H3 References

- Use Pinokio's saved Hugging Face login for gated model access. Ideogram 4.6
  downloads on first use after approval. Models settings also offer a manual
  download.
- Keep dialogue tied to the intended character and voice through H3 References
  enhancement. Resolve unambiguous first-name cues and recover incomplete
  drafts while preserving the source dialogue and audio settings.

### Optional GGUF CUDA kernels

- Update the optional GGUF CUDA kernels to 1.0.34 and verify all four SHA-256
  pins. Maestro's GPU self-test passed on Windows with CUDA 12.8 and 13.0.

## [4.4.0]

### Media import and Gallery

- Import eligible public YouTube, X, Vimeo and Instagram Reel links or direct
  audio and video URLs. Use the link button beside media inputs in Studio,
  Director, Editor, Character Library, Media Flow and supported workflow inputs.
- Preview a selected range, import a trim or the full clip, and choose whether
  to keep video, extract audio or save at a smaller resolution.
- Save a video trim to Character Library with optional embedded audio as its
  voice reference. Use the 3- and 5-second shortcuts for short references.
- Play gallery audio with a spectrum that responds to playback.

### Local writing and Director

- Add experimental Qwen4 35B A3B local text writers for Studio enhancement and
  Director planning. Choose Kitani's Uncensored GGUF or the WanGP Auto and
  Low VRAM profiles. WanGP uses a 64K context, CPU experts on 8–12 GB GPUs
  and DFlash2 in Auto on compatible hardware.
- Add an optional singer count for music-video analysis. Auto stays the default.
  Keep portrait identities and scene-photo location details separate in H3 shots.
- Keep style descriptions and static props out of required music-video story
  events, while preserving authored actions. [Issue #266](https://github.com/Blizaine/Maestro/issues/266)
- Preserve the exact soundtrack cuts through LTX-2.5 prompt review and
  rendering. Recover saved reviews that retain the original cut lengths.
  [Issue #265](https://github.com/Blizaine/Maestro/issues/265)

### Post-release follow-up (2026-12-09)

- Scrub imported videos on a filmstrip, drag the trim handles, zoom into the
  selection, and use the exact in and out time fields when needed.
- Apply a saved character to a supported References slot directly from the
  import dialog, including replacing an existing reference in place.

## [4.3.1] — 2026-12-02

- Expand Ming Image 0.2 Design resolution presets. Use **2K** for the largest supported
  canvas at the selected aspect ratio and keep one **720p** option.
- Open the Civitai Model Browser on **All base models**. Group bases by Video,
  Image, and Audio and offer an optional filter for the selected model.
- Add native Civitai import targets for compatible MiniMax H3 Image,
  Ming Image Design, Ideogram 4.0, and LTX-2.5 weights. Add ACE-Step LoRA
  validation and YuE2 Artist bundle imports.
- Request structured local-writer output for Ideogram 4.0. Increase the caption
  budget and retry a truncated draft from the original prompt. Apply the same
  enhancement guide to compatible imported Ideogram checkpoints.
- Recover stale Agent Access backend registrations after Windows reuses a
  process ID. Preserve active backend ownership during startup and lifecycle
  checks. [Issue #261](https://github.com/Blizaine/Maestro/issues/261)

## [4.3.0] — 2026-12-01

### Studio and finishing

- Add Kandinsky ImageSR 2.0 with 2× and 4× upscaling and a Creativity control.
  Experimental Kandinsky Video SR 2.0 supports 2×, 2.25× and 4× with the source
  soundtrack preserved. Both are available in Studio and Media Flow.
- Add optional Self Refiner for H3 Fused Frames and References, Sol3 attention
  for compatible H3 models and SparseGP for FlashVSR. Recheck newly written
  FlashVSR+ checkpoints and H3 Veda predictors before reusing cached checksums.
- Add NVIDIA H.264 and H.265 encoding with software fallback. Opt in to
  background saving for eligible single-window H3 Frames clips under
  Settings → System → Output Codecs.
- Reuse unchanged LoRA weights between jobs when enabled and memory permits.
  Clear Maestro's Triton cache from Settings while the workstation is idle.
- Add ProRes 422 MOV export in Editor and fix Windows media-preview cache
  races when multiple previews build at once.

### Generation models and Worlds

- Add experimental Ideogram 4.0 FP8 for local text-to-image posters and
  typography up to 2048 pixels per side. Generate builds structured captions
  automatically from plain prompts. Prompt enhancement preserves explicit
  style directions and normalizes single-color palettes and narrow default
  title boxes. The model uses Ideogram's non-commercial terms.
- Add Ming Image 0.2 Design for structured layouts, single-image edits, and
  optional RGBA PNG output. Add SenseNova U1.6 8B MoT for image generation and
  editing, with 4-step and 8-step accelerator profiles and optional text review.
  Download the critique from the image's Gallery action menu.
- Expand model-specific image and video prompting guides for Studio enhancement,
  Director writing and MCP authoring.
- Add experimental ABot-World Iris in Worlds. Create from a starting image,
  add optional character views, and queue movement or text events.
  Capture a frame, save world state, or record the silent 16 fps clip chain.
- Reconstruct a scene with experimental LingBot-Map 2. Submit ordered photos or
  a video with at least eight overlapping views of a static scene. Download a
  Gaussian splat, point cloud, and camera poses at relative scale. The model
  requires 16 GiB RAM, 8 GiB VRAM and acknowledgement of its non-commercial terms.
- Add experimental MAGI-2 Preview in Video Frames. It uses an isolated runtime
  and offers fixed 10-second text-to-video and start-image clips with sound.
  The preview requires 96 GiB of system RAM, 8 GiB VRAM and optional model assets.

### Director, setup, and reliability

- Retain individual clips from supported seamless Director renders. Retake a
  single clip and rejoin the project at the requested duration.
- Bind H3 dialogue to the declared character and validate every window. Apply
  HyperFlow's sampling settings consistently in Director. Recover long-song
  plans in sections and continue from accepted checkpoints.
- Add Bonsai 2.5 27B Q2 and a smaller Inkling 2 Mini writer option. Preserve
  hosted provider settings and discover OpenAI models with its standard URL.
- Resume interrupted CivitAI checkpoint downloads after verifying the remote
  file identity. Allow authorized MCP actions with an empty request body.
- Show prompts and available thumbnails in the queue. Refresh active generation
  previews when Studio returns to the foreground.

## [4.2.0] — 2026-11-23

Public Main and Dev release. See the [v4.2.0 release notes](docs/RELEASE_NOTES_V4.2.0.md).

### Director and creative workflows

- Preserve named H3 References dialogue speakers through prompt enhancement.
  Validate dialogue and reference attribution in every window before rendering.
  Allow complementary images to describe one subject while retaining separate
  identities for distinct saved characters.
- Checkpoint accepted music-video plans and repair failed batches while keeping
  story events in order. Scope each shot's visual and voice references to its
  cast and recover completed clips during assembly.
- Audition a new singing voice in Director with **Sung by**. SeedVC can convert
  lead vocals or duet parts while retaining the accompaniment and song timing.
- In Director Delivery, export timed song lyrics as an SRT caption track and
  queue upscaling for a selected shot or an already joined cut.
- Anchor the start or end of a supported Director shot to a neighboring take.
  Dependent shots are marked for regeneration when their source take changes.
- Preview Recipes with short, muted video samples and apply them with their
  required model, media and prompt guidance. MCP clients can read recipe
  guidance too.
- Extract and edit up to four Remake keyframes in Studio Image and return them to
  their original slots. Experimental BFS Aligned Swap uses one identity image
  with the original clip's framing and soundtrack.
- **Keep source audio (output only)** in Studio References copies the selected
  reference soundtrack into the finished clip without passing it to H3 as
  driving audio. Remember the choice when reusing the clip's settings.

### Models and acceleration

- Add pDMD 2- and 4-step presets for MiniMax H3 Image text-to-image and reference
  editing, alongside the native 6-step reset preset.
- Add experimental H3 HyperFlow Flash 14B for Frames and References with 4, 6 and
  8 Euler steps and optional two-pass generation.
- Add the WanGP v20.10 pi-H3 FL2VA 2- and 4-step Frames recipes, plus dedicated
  Pruned and Full DWD models that produce pixels in the final denoising pass.
  The DWD variants load their matching accelerator LoRAs automatically.
  Apply low-rank and bias changes in Pruned timestep layers, and match the
  published audio/video schedule, seeded noise and audio tail.
- Add experimental LongCat Avatar 1.6 Distilled with 25 fps output, an 8-step
  scheduler and streamed audio conditioning.
- Add experimental ZONOS3 Mini speech with support for 43 languages, 27 built-in
  voices, reference voice cloning and delivery controls.

### Reliability and performance

- Use the driving media for Studio References and Avatar automatic duration,
  respecting its window geometry. Track denoising speed per pass.
- Add Face Refiner blending, face selection, audio guidance and before/after
  comparison.
- Select H3 attention head splitting from available VRAM in Auto mode and reduce
  peak VAE conversion memory. Independently configure manual splitting.
- Add Extreme attention input chunking for supported model paths and optional
  SageGP Precise, Fast and Adaptive attention. Availability depends on the GPU
  and installed kernels. Extreme chunking trades some speed for lower peak VRAM.
- Assemble supported native sliding-window MP4s incrementally, preserving audio
  and frame timing. Window assembly is scoped to the active job.
- Pin optional WGPKernels 1.5.0, correct Wan 2.2 guidance defaults and respect
  compile opt-outs. Fix FlashVSR streamed cache shapes and padding, omit
  unsupported fields from compatible Gemini requests and improve LTX 2.5
  second-pass failure reporting and cleanup.
- Fix legacy Python 3.10 updates in Pinokio by resolving the pinned ONNX Runtime
  GPU wheel across the configured package indexes. Retrying Update completes
  setup if an older launcher hit this error after pulling the fix.
  [Issue #241](https://github.com/Blizaine/Maestro/issues/241)

## [4.1.1] — 2026-11-10

- Reserve GPU memory for reference-heavy MiniMax H3 Image renders. Auto-Tune
  switches fully resident models to a streaming profile based on available
  VRAM and RAM, retaining the requested canvas and all references.

## [4.1.0] — 2026-11-10

- Add experimental MiniMax H3 Image to Studio Image Generate. Generate from text
  or edit with up to 16 ordered source images at native 1K, 2K and 4K.
- Add H3 Remake for replacing people or editing a scene, Regenerate 2K, H3
  accelerator options, Director final takes and RelayVSR 2× video upscaling.
- Add exact-text CPU title cards to the agent creation workflow and optional
  detached opening, intertitle and end cards in Director planning. Keep cards
  separate from character references; wrap opening/end cards around the muxed
  master to preserve soundtrack synchronization. Audio-locked intertitles need
  an explicitly reserved Editor timeline.
- Add agent-authored finishing into a new editable Editor project: ordered
  clips/cards, narration, music and sound effects, gains, fades, declared speech
  ducking and optional software export.
- Add actual-media take inspection with software decoding, five sampled stills,
  a contact sheet and optional audio preview delivered directly to MCP clients.
  Creative judgments remain explicit agent observations, never an automatic pass.
- Add durable, owner-scoped polish budgets for selected Director takes. Reuse
  original request IDs after uncertain responses; source fingerprints and receipt
  guards prevent stale or repeated retakes.
- Accept the pinned PDD adapter's BF16 head tensors and fit them in FP32. Retain
  PTD's separate format checks. Improve Director source-action actor/origin
  validation without relaxing genuine ordering or object requirements.
- Retain H3 reference voice handoff diagnostics without claiming that prompting
  guarantees identity or voice matching.
- Recover stale Agent Access registrations on Windows when complete OS process
  enumeration proves the recorded PID is absent. Preserve conservative refusal
  for live processes and incomplete or unavailable process checks.

- Restore a recorded video's duration when loading MCP/API or older clip
  settings without Studio's duration-planning hint. Do not reinterpret a saved
  single clip as a new prompt-based Auto timeline; retain explicit saved
  planning modes and continuation geometry.
- Allow experimental 4–12 denoising steps for Pika H3 Flex Frames and References.
  Keep the released six-step schedule as the recommended default, preserve the
  selected count when reusing settings, and retain the managed adapter, guidance
  and video/audio shifts. Other counts are sampling experiments, not trained
  quality presets.

See [v4.1.0 release notes](docs/RELEASE_NOTES_V4.1.0.md) and the
[agent filmmaking guide](docs/Agent-Filmmaking.md).

## Repository maintenance - 2026-10-31

- Organize public integration records and testing guides under `docs/technical/`
  and `docs/testing/`, with linked indexes.
- Move optional developer launchers to `tests/pinokio/`, the shared profile helper
  to `scripts/pinokio/`, contribution guidance to `.github/`, and the launcher
  icon to `docs/images/`. Remove the unused legacy UI screenshot.
- Archive maintainer working plans privately and remove them from the public
  branch tree. Extend the repository guard to reject private notes, local
  configuration and runtime artifacts without printing their contents.

## [4.0.0] — 2026-11-04

Public Main and Dev release. Experimental features and validation limits remain
documented in the [release notes](docs/RELEASE_NOTES_V4.0.0.md).

**4 November — Release preparation and reliability:** add optional ComfyUI
model-folder reuse, typed API workflow imports, component pickers and explicit
Native/Comfy routing, including supported Director paths. ComfyUI remains
separately managed and off by default. Fix wrapped H3 encoder namespaces,
Director scene-image handling with no image-generation model, selected join
codecs/containers, suspended preview recovery and several runtime name errors.
Reference enhancement now distinguishes character, motion and scene videos,
keeps vocal IDs separate from Subject IDs, and preserves authored speech when
repairing a rejected draft. Recover a narrowly identifiable final dialogue-tag
typo, avoid shorter automatic word targets for supplied lines, keep named props
from stealing dialogue ownership, and include actual failures in repair requests.
Update the README image and release documentation.

**2 November — Agent Access and testing updates:** built-in Local MCP and
authenticated Remote MCP can be enabled independently. Add scoped clients,
model-aware authoring guides, saved references, asset transfers and agent-authored
Studio/Director plans, including native song analysis for music videos. Existing
Pinokio and LAN browser access remains available. Pika References now accepts
exact source-audio conditioning; fix independent-shot offsets, character-label
bindings and native Director module identity. Add experimental FastH3 LoRAs,
shared Turbo LoRA filters, failed-job settings/LoRA details, speech chunk status,
shorter Editor tracks and an adjustable timeline divider. Keep checkpoint-table
compatibility fitting on CPU even under a different global tensor device.

Label public Dev v4.0.0 in preparation for the next public Main release.
The first visit to v4 switches existing and new browser profiles to Graphite
Studio in Dark mode. Apply that one-time change before the UI mounts, then
retain any theme or appearance the user chooses afterward, including across
reloads and v4 patch updates. Other preferences stay unchanged.

Include the upgraded Editor, reviewable Auto-edit, animated titles in Studio
and Editor, chroma key and transparent MOV export; compact pinned Studio
controls, mobile/startup recovery and a resizable gallery thumbnail panel.
Near-widescreen gallery videos retain native proportions without edge gaps.

Add experimental Pika H3 Flex Frames/References to their default enabled
lists, retaining explicit workflow visibility choices. Enable native H3
sliding windows with generated motion/boundary/stereo-audio history and
canonical References inputs, fixed six-evaluation sampling and exact joined
frame totals. Preserve saved sequence geometry and native single-pass durations.

The release also includes the post-Main v3.3 ports and fixes: MOSS reference
editors/caches/HQ vision, Fibo 2.0, Qwen reference caches, H3 accelerators/PTD/
two-pass generation, FlashVSR+ Turbo, optional kernels, Worlds and Profile 0.
Image prompt guides preserve requested media/styles, model-switch validation
is repaired, and successful HTTP access lines are quiet by default.

See the [v4.0.0 release notes and limits](docs/RELEASE_NOTES_V4.0.0.md) for the
reviewed three-workstation qualification and later regression coverage.

**31 October — Reference enhancement fixes:** use the selected media's character
and voice bindings consistently in Enhance Now, Enhance on generation, and H3
generation. Scene and style references no longer shift character IDs; composition
and object references remain separate from character identity. Reconcile older
tagged prompts from explicit identity evidence, and reject conflicting speaker
cues before voice selection. Accept harmless dialogue spacing and line wrapping
without weakening checks for changed words, language, speaker ownership, turn
order, or duplicated dialogue. Verified prompt attribution with Qwen and Gemma
for both Scene and Composition; these checks do not certify rendered quality.

## [3.3.0] - 2026-10-26

**Gallery:** resize the thumbnail panel with a draggable, keyboard-accessible
divider. Previews scale with its width, and the main gallery shares the available
space. A gallery-toolbar button replaces the protruding tab and phone's floating
opener; panel width and desktop visibility are remembered per browser.

**Appearance:** add Graphite Studio, a matte charcoal theme with flat orange
actions, quieter neutral borders and a matching light variant. It is the
default for fresh browser profiles; saved theme choices remain unchanged.
The header uses a flat rounded-square M mark that follows the selected theme's
accent color.
Dark, Light and Auto modes apply the same palette before the UI mounts.

**27 October image and terminal fixes:** add Krea 2 generation/edit prompt guides;
preserve requested image media and styles across Studio, raw image writers and
Director image rules; distinguish FLUX 3 Base from the distilled variant. Remove
forced photograph/static-pose wording and unconditional source-lighting rules.
Fix FLUX 3 image generation rejecting unrelated model-mode settings. Quiet
successful HTTP access logs while retaining failures, warnings and startup logs.

**27 October Dev follow-up:** MOSS SFT/HQ reference editors and caching, HQ v5
vision conditioning, model-switch validation and native reference geometry;
Fibo 2.0 and rectangular VAE decoding; H3 PTD and optional two-pass refinement;
experimental queued Worlds and opt-in VMM/Profile 0. Includes the integration
fixes found during bounded three-workstation pilots and subsequent workstation
01 user tests. These are functional checks, not matched speedup or general
editing-quality claims. See the release notes for compatibility and limits.

Public Dev testing release of the first October WanGP porting batch. Main
remains v3.2.5. See the [v3.3.0 Dev release notes](docs/RELEASE_NOTES_V3.3.0.md).

- Add optional WGPKernels 1.4.2 / GGUF CUDA 1.0.29 installers with supported-stack
  checks, hash-pinned assets, stale-version upgrades and newer-manual-pin retention.
- Add opt-in Qwen Image 2.1 INT8 VRAM/RAM reference caches with conservative
  memory guards, independent CFG branches and scheduled-LoRA invalidation.
- Add four pinned LightX2V H3 standard accelerator recipes and apply their
  video flow shifts at runtime without changing fixed distilled schedules.
- Add separate FlashVSR+ Turbo upscaling through Post Processing, Tools and
  Editor, retaining saved FlashVSR v1.1 selections and model-specific caches.
- These ports have CPU regression/build coverage; matched GPU speed, memory
  and quality validation is pending. See [port scope](docs/WanGP-October-2026-Ports.md).

## [3.2.5] - 2026-10-24

Public Main and Dev release of the 23–24 October Dev updates. See the
[v3.2.5 release notes](docs/RELEASE_NOTES_V3.2.5.md).

Updates promoted from Dev, 23–24 October:

- Enable full Fish acceleration on supported RTX 30-series runtimes with
  Fish-specific SDPA attention, Triton and FLA checks. Preserve explicit Legacy
  choices and the existing GPU cache/graph memory guards.
- Add Fish Drama 3 Small with a pinned audio.cpp runtime, bounded streaming
  synthesis, expert offload for smaller GPUs, voice references, Auto duration
  and explicit native completion/cap evidence. Keep the full Fish models.
- Improve speech draft recovery and exact-anchor performance directions;
  retain incomplete drafts, skipped edits and clear review reasons.
- Let Speech Write follow the selected clip duration unless the brief or a
  positive draft-length override supplies a target. Count spoken words without
  cues, attempt bounded short/repeated-section recovery, and warn about
  incomplete or substantially overlong drafts while preserving available text.
- Improve Fish's writer guide and output contracts for inline delivery cues
  and word-level performance tags. Preserve all seven paired delivery tags
  and local phoneme spans through cuts, keep speaker cues correctly scoped,
  and allow 60 seconds of recent complete-turn history for new settings.
  Preserve saved history choices and record effective per-part conditioning.
  Native writer compliance and voice continuity still need listening tests.
- Tune Fish one-frame expert execution with reusable scratch, direct output
  casting and parallel down projections with ordered FP32 reduction. Add bounded
  packed-expert GPU caching when the complete bank does not fit, and a separate
  audio-tower sampling graph while CPU routing/cache transfers remain eager.
  Verify placement and preserve cache/RNG rollback, with CPU/eager fallbacks.
  Honor Fish's declared vLLM offload support instead of silently selecting
  Legacy outside profiles 1/3. Keep unsupported FP8 formats on CPU and leave
  GPU/staging-RAM headroom. Native INT4/cache checks passed on 24GB, 12GB and
  8GB cards; short full and Small speech runs subsequently completed on both
  smaller workstations. See the release notes for measured scope and limits.
- Preserve complete enhanced speech scripts when normal storytelling phrases
  or dialogue refrains repeat. The generic prompt repetition cleaner could
  truncate Fish narration mid-sentence and discard its ending.
- Add native whole-frame CUDA Graph decoding for Fish's vLLM engine when all
  dense decode weights and complete expert banks are resident on one GPU.
  Capture each speech part after prefill, restoring caches and RNG after warmup;
  retain eager decoding for offloaded profiles or unavailable capture. Preserve
  EOS, uncapped sampling, cancellation, duration bounds and long-form reports.
  Traverse MMGP's parent references and tied weights once, so empty LoRA hooks
  cannot cause a recursion error and silently disable graph capture.
- In one matched short RTX 4090 take, graph decoding took 1.66s instead of
  26.76s for the same 131 frames; decoded audio samples matched exactly.
  Whole-job time was 21s instead of 45s, including loading/reference work.
- Remove redundant GPU-to-CPU expert-ID bound checks from Fish's internal
  top-k routing path, avoiding eighty CUDA scalar reads per decoded frame.
  Preserve direct-call validation and CPU behavior. The isolated speedup from
  this bound-check change alone has not been measured.
- Add saved Speech writer instructions and approximate draft-length targets.
  Long stories/dialogues use bounded planning and section drafting with
  continuity, continuation and review warnings instead of a single 2k response.
  Fish synthesizes long scripts in safe chunks into one file with a one-hour
  whole-output bound, bounded codec/history context and incomplete-part reports.
- Add Fish-only Auto speech length with a script/context-bounded safety budget
  and an optional manual maximum. Preserve saved positive limits and fix the UI
  replacing sub-30-second Fish limits with the model's longer default. Duration
  is a maximum rather than a pacing target; natural pauses still depend on Fish.
- Fix Fish Drama 3's Top-k 0 path to disable the cap instead of becoming
  greedy. Use no-cap defaults for new Fish speech settings and expose Top-k /
  Top-p in Advanced Generation. This addresses an upstream-documented silence
  trigger; complete speech and voice similarity still need a matched render.
- Support Eros Max beta6's retained BF16 main layers and 11 additional INT8
  projections, validating every quantized layer. Identify the verified beta6
  hybrid by its file identity/checksum, enable both modes with its original
  FL2VA adapter basis, and apply its creator's 8–12-step 10/3 recipe.
  Preserve FP32 output-head compute locks through quantized loading and retain
  FP32 scale storage when adapting the BF16 CPU fallback.
- Clarify that importing a Ref2VA/hybrid H3 checkpoint enables Frames and
  References with one shared file. Prevent stale per-workflow visibility
  defaults from hiding newly imported companions; preserve existing opt-outs.
- Adjust Auto-owned native H3 placement on Windows 16GB RTX 50-series / 64GB
  RAM hosts: use Profile 4 and retain the existing workspace guard's feasible
  residency allowance instead of imposing an additional 3 GiB ceiling. Preserve
  manual settings, clamped-workload protection and the other hardware tiers.
  This addresses identified placement differences; recovery of the reported
  RTX 5080 slowdown still needs a matched hardware test. See the
  [16GB H3 placement review](docs/H3-16GB-placement.md).
- Support the mixed W4A8/INT8 ConvRot layout used by the 13GB Eros Max beta5
  checkpoint, including per-layer W4A8 weight groups of 4, 8 and 16. Preserve
  per-layer validation and reject conflicting descriptors. Accept finite
  BF16/FP16 AdaLN curves through the runtime's existing FP32 interpolation.
  Retry transient bounded descriptor reads once and show specific
  access/network/range failures. See the
  [H3 checkpoint import guide](docs/H3-checkpoint-import.md).
- Reuse a completed soundtrack cache entry when concurrent preparation windows
  collide on Windows. Failed publication still raises when no usable cache
  exists, and each request cleans up its own temporary file.
- Recover H3 Director plans with repeated source-action allocations or missing
  physical-continuity metadata using at most two compact repair requests.
  Preserve accepted shot content, timing, dialogue and camera instructions;
  keep strict validation and retain failures when metadata cannot be repaired.
- Update the speech result wiring regression to cover both full Fish and Small
  partial-output reports and warnings after the shared architecture path changed.
- Preserve manual Fish duration selections when a newer UI connects to an older
  backend without the newer speech capability fields. Keep Auto unavailable
  there and clamp zero to the supported minimum before submission.
- Avoid a native CPU BF16 INT8 kernel crash exposed by the mixed-checkpoint
  regression. Use bounded blocks of explicit CPU math while preserving stored
  FP32 scales, BF16 rounding and bias behavior. CUDA execution is unchanged.
  Retain numeric loader coverage and expose native fault traces in CI.

## [3.2.0] - 2026-10-22

Public Main and Dev release, including the 20–22 October Dev preview fixes. See the
[v3.2.0 release notes](docs/RELEASE_NOTES_V3.2.0.md).

Dev follow-up fixes, 22 October:

- Prioritize Studio/Director model controls during UI startup, defer gallery
  scans and writer discovery, and load hidden panels on first use. Recover
  failed startup reads automatically with a visible Retry control, including
  mobile reconnects after a server restart. Compress large model-control JSON
  and hashed UI assets without changing media or event-stream delivery.
- Keep mobile mode, workflow and reference controls visible when browser chrome
  or a restored tab changes the viewport height. Compact the sidecar only for
  a focused text field with an actual keyboard-height reduction; restore its
  controls on blur and browser return without requiring a refresh.
- Show workspace loading throughout initial gallery startup, including saved
  folder restoration, so model controls no longer hand off to a blank gallery
  or premature empty-state message before the media request starts.
- Fix H3 enhancement falsely treating motion-video retention entries as new
  characters. Save writer drafts and specific rejection reasons locally for
  Studio and Director, including failed/interrupted requests. Review them in
  Studio's prompt history or the Director Dashboard.
- Preserve accepted multi-window prompts during focused repairs and retain
  usable camera cards when a repair call fails. Keep incomplete schedules
  reviewable without replacing them with one repeated original paragraph.
- Give video soundtracks explicit audio roles in Studio and Director: preserve
  soundtrack, voice, music/sound style, sound effect, ignore, or the previous
  generative audio-reference behavior. Existing saved checkbox settings retain
  their meaning. See [H3 reference audio and draft recovery](docs/H3-Reference-Audio-and-Drafts.md).
- Restore all fifteen optimized MiniMax-Music3 downloads from a surviving
  Hugging Face snapshot, repair three local-writer vision projector downloads
  while reusing existing cached filenames, and correct the hidden Z-Image
  eight-step ControlNet BF16 export and YuE2 model-weight license link.
- Carry each Director shot's visual style into the complete H3 frame, including
  subjects and backgrounds. Preserve it through saved projects, resume, native
  timeline splits and individual clip reruns, while keeping edited prompts
  authoritative.
- Stop treating the noun in choreography descriptions such as "dancing with
  spins" as a mandatory story action, or the requester in "I want" as its actor.
  Keep genuine first-person actions and the original creative brief intact.
- Clarify music-video planning instructions for rendering style, visible
  performance across a clip, and matching loop composition and camera position.
  Preserve explicitly requested stillness and timed holds.

Dev follow-up fixes, 21 October:

- Use checked video-track bounds for Viggle Animate's timeline, source frame and
  submitted trim so a longer soundtrack cannot trigger a false out-of-range
  error. Recheck restored settings, clear bounds across source/workflow changes,
  and validate ranges before character preparation. Reconcile measured full-file
  audio tails while retaining rejection of genuinely invalid selections.
- Repair H3 VDN Full and Pruned module/default-LoRA downloads and the bundled
  eight-step Turbo preset after the old Hugging Face revision stopped serving
  them. Redirect the four known obsolete URLs retained in saved presets and
  reuse existing local files.
- Incorporate PR #189's conditional clone before Face Refiner overlap blending,
  fixing inference-tensor writes on clips longer than one refinement window (#188).
- Preserve saved Studio generations when optional Media Flow finishing fails,
  retaining a visible warning in queue history, completion notices and output
  processing metadata. Standalone processing jobs still report their own failures.
  Gate Windows 11 DLSS Neural Rendering on a bounded cached native evaluation,
  rather than installed files alone; refresh retries the probe while idle (#190).
- Add Windows 11 DLSS internal edge padding for the output-size alignment
  pattern reported in #190, padding frames and motion/depth guides together
  and cropping back to the requested even-rounded dimensions. Check padded
  native limits before worker startup and make the small availability probe
  exercise an unaligned 1.5x request. Native RTX 5090 confirmation is pending;
  the pinned binaries and separate Windows 10 backend are unchanged.
- Tile WGPKernels row preparation within its native row limit and temporary
  memory budget. Preserve valid manual INT8 backend choices when reapplying
  Auto-tune and return the settings actually applied to the UI (#191).
- Verify the existing Qwen 2.1 processor repair against all ten public replacement
  assets, with fresh-install and cached-download regressions (#192).
- Normalize unambiguous external-LLM music-arc JSON containers against Director's
  fixed timeline, with bounded corrective retries. Keep exact group coverage,
  unique indices and source-action assignments enforced (#193).
- Keep the complete music-outline response format in the prompt when an LLM
  endpoint cannot enforce structured output. Accept unambiguous row-local `beat`
  and `prompt` aliases for `visual_beat`, while rejecting conflicting values,
  incomplete rows and invalid timeline or source-action assignments.

- Add experimental FastH3 V2 eight-step text-to-video with generated audio,
  its trained VSA-H3 attention and fixed DMD sampling recipe. Keep it separate
  from ordinary H3 accelerators, LoRAs and reference workflows.
- Add experimental FastH3 OmniRef eight-step generation with ordered image,
  video and audio references, native 32-head PDD sampling and trained VSA-H3
  attention. Require at least one image or video reference and reject unsupported
  continuation, Director and extra-LoRA routes instead of using an incompatible recipe.
- Use official, pinned Omni Comfy BF16, INT8 ConvRot and FP8 exports. Reuse the
  byte-identical earlier INT8 download. Offer the QAD-trained NVFP4 export as a
  separate experimental model for supported Blackwell GPUs with a native kernel;
  preserve fused quantized QKV and retained FP32 heads/AdaLN precision.
- Repair Qwen Image 2.1 processor downloads after upstream asset moves, using
  a verified replacement source and canonical filenames for generation and
  prompt enhancement while reusing existing local processor files.
- Reduce Qwen 2.1 final VAE decode memory by omitting unused temporal caches,
  and address thin tile-boundary lines with full-sized edge tiles, at least
  512px context in lower-memory modes, overlapping interiors and FP32 CPU blending
  before one final pixel conversion. Denoising and final decode remain separate
  memory stages; decoder checks do not establish that every full render fits 8GB.
- Document source contracts, hardware requirements and validation limits. FastVideo's
  public near-real-time OmniRef measurements used eight GB200 GPUs; Maestro does
  not yet include its full FP4-attention/NVFP4-decoder acceleration stack.

## [3.1.0] - 2026-10-19

Public Main and Dev release. See the
[v3.1.0 release notes](docs/RELEASE_NOTES_V3.1.0.md).

- Restore H3 VAE x2 downloads from a verified replacement Hugging Face
  revision after the old file URLs started returning 404. Keep the same
  checkpoint size/SHA-256 checks and reuse existing downloads.
- Align MOSS enhancement with the official caption/layout guidance: compile
  top-left pixel drafts in code, preserve literal text/comments and artist tags,
  and add character, multi-panel and collage layout controls.
- Support mixed-precision H3 checkpoint exports with retained FP32 I/O and
  compressed AdaLN weights, preserving their precision during loading. Missing
  SafeTensors QKV metadata now requests an explicit layout choice. Keep optional
  Turbo LoRA schedules separate from the base recipe and respect negated sampler advice.
- Restore H3 References compatibility with explicitly declared legacy speaker labels
  and repeated speakers within a clip, sharing ownership rules between generation
  and prompt enhancement. Keep independent Subject/voice numbering and reject
  ambiguous bindings; stop treating shot and production labels as character names.
- Repair Viggle Animate and Face Refiner downloads after the upstream Hugging
  Face repository removed older revisions. Reuse existing cached files.
- Preserve H3's decoded 8-bit pixels in Face Refiner instead of applying its
  legacy floating-point conversion twice, which washed out refined faces.
- Enable compatible FLUX 3 Klein LoRAs for Distilled and Base, including
  native/Diffusers naming conversion and per-step multiplier schedules; restore
  the existing LoRAs & presets controls for these models.
- Add the Flux 3 Klein Civitai browser filter for Distilled and Base tags and
  route supported Civitai/Hugging Face LoRA imports to the shared `flux3_klein` folder.
- Add the MOSS Image Civitai filter and native LoRA imports for Base and SFT,
  with per-step multiplier schedules during generation.
- Recognize Civitai's explicit Krea 2 Turbo label for checkpoint imports and
  LoRAs, retaining checkpoint layout validation and the correct Turbo recipe.
  Interpret supported NVFP4 packed tensor dimensions using verified scale
  descriptors instead of rejecting them as a mismatched architecture.
- Release Recast timeline tracking arrays before generation after their mask,
  reference and shot files are saved. Record SCAIL-2 placement/workload settings
  and actionable host-memory diagnostics without changing generation defaults.
- Add MOSS Image 5B Base and SFT with public, pinned BF16/INT8 ConvRot
  downloads, native text conditioning and Euler sampling. Image Generate gains a
  MOSS layout editor with centered-pixel boxes, exact text fields and a dedicated
  canvas-aware prompt-enhancement guide. SFT is enabled once in the image picker;
  Base is available through Manage models. These models generate from text and
  layouts; they do not accept reference images or masks.

## [3.0.0] - 2026-10-18

Public Main and Dev release. Supersedes the unreleased
v2.7.0 candidate. See the [full release notes](docs/RELEASE_NOTES_V3.0.0.md).

- Promote the tested 8-GB / 32-GB H3 Fused Frames and References 720p starting
  recommendation to 10.1 seconds in Studio and Director. Keep Pruned, lower-RAM
  and larger-canvas defaults conservative and preserve saved manual choices.
- Document the three-system Main/Dev release benchmark pilot, including the
  separate completed laptop Main rerun, memory pressure and untested workloads.
- Harden optional Windows test SSH setup and diagnostics for a dedicated local
  account, explicit host-key ownership and paths containing spaces.
- Improve H3 Studio continuity instructions across camera cuts and reference
  windows: preserve concrete accepted visual endpoints, omit shared location
  itineraries from individual windows, link source-established object views,
  and give fallback camera changes distinct coverage. Add a bounded advisory
  continuity review for single-window multi-shot enhancement; preserve valid
  drafts when a proposed repair cannot pass the existing contracts.
- Incorporate WanGP v18.10: public ungated Flux 3 Distilled/Base sources with
  BF16/INT8 and hardware-gated NVFP4 options; a visual layout/reference-region
  Prompt Helper; Fish Drama 3 expressive speech with up to three references,
  transcript completion and contextual chunks (native CPU experts, portable
  fallback and a capability-gated graph-free vLLM path);
  optional WGPKernels; H3 LightVAE BF16/INT8; and the dated FL2VA TaoMate recipe.
- Add a native Flux 3 Klein 5.6B image adapter with its 16-step default,
  reference-image editing, MMGP component offloading and verified on-demand
  downloads (now public WanGP mirrors). Real-checkpoint text-to-image, single-reference editing
  and two-reference composition passed on the RTX 4090 at 1024 × 1024. Clear
  stale reference-mode flags on Flux 3 submission; a ten-reference 1280 × 720
  runtime test also completed, with subject-retention limits documented.
- Give Flux 3 separate generation and reference-edit enhancement guides, with
  ordered native reference bindings, exact-text and subject-role preservation,
  and cleanup that retains valid multi-reference captions.
- Group Director shot files beneath the latest joined video, collapsed by
  default. Expand clips on demand with their normal actions, edit Director shots
  and rejoin current takes into a new final. Keep search, Favorites and unjoined
  runs discoverable; import cancelled runs into the Editor from surviving shots.
- Preserve explicit reciprocal combat in Director music-video concepts, including
  collective participants and requested power use. Recover an omitted fight at
  its assigned outline beat without replacing the other shots; allow continuing
  exchanges after that first fight instead of reducing the concept to singing.
- Repair YuE2 song-generation downloads after upstream repository history
  consolidation removed the original pinned snapshot. Use a verified replacement
  snapshot for inference and optional training, preserving installed weights and
  existing artist-style compatibility.
- Add Underdog Saluki 27B IQ2-Mix Uncensored to the local LLM picker, with
  its upstream Q8 vision projector, 32K context, quantized KV cache and
  model-aware thinking/sampling. Downloads remain on demand. Add an off-by-default
  **MTP acceleration — Experimental** opt-in for compatible local writers,
  with runtime checks, actual loaded-mode status and application on the next load.
- Refresh shared H3 Studio/Director duration recommendations for current
  resource tiers, including tested 24 GB Fused Frames native 1080p and explicit
  estimates for smaller/intermediate GPUs and RAM. Show recommendation provenance;
  exceeding a starting point no longer implies a likely OOM. Keep manual timing
  and the opt-in extended range. Explain packed-row guidance as normalization
  paths and scope older dense timing warnings away from SLA/Veda.
- Show measured video duration on gallery cards and side thumbnails before
  playback, retaining image posters and lazy browser video loading. Read only
  visible media headers, share bounded lookups and refresh replaced-file facts.
- Add opt-in experimental SLA Sparse Attention for Full and Pruned H3 in
  Frames and References. Preserve Fused's default SLA recipe.
- Add opt-in experimental Veda learned sparse attention for Full, Pruned and
  Fused H3 Frames/References, with verified predictors downloaded on first use.
  Keep unsupported and specialty checkpoint routes excluded.
- Stage compatible SageAttention buffers on SM86 GPUs such as the RTX 3080 Ti
  to reduce temporary allocation lifetimes without changing manual attention choices.
- Restore individual Director clips into Studio from their own prompt, seed,
  timing and media inputs; retain full Director restore for joined videos.
  Reconstruct supported older clip recipes without rewriting saved media.
- Keep a restored Director clip's duration and window geometry through model
  and resolution hydration, so Auto does not silently add another window.
- Extend H3 reference identity matching to qualified character names and semantic
  IDs, retaining unique picture ownership and distinct-character checks.
- Use character-neutral wording in shared Director and H3 reference instructions
  so identity guidance also fits animals and creatures.
- Save Editor Director prompt drafts with their shots, independently of the
  last rendered prompt. Keep drafts through deselection and failed reruns,
  show persistent shot-local errors, and report the actual Director clip number.
- Match semantic cast IDs such as `dragon_creature` to their named H3 image
  references. Repair unambiguous duplicate compiler-generated identities on
  rerun, and retain appearance descriptions such as “scary-looking.”
- Keep H3 music-video physical direction in the visible shot prompt instead of
  requiring an auxiliary free-text state ledger. Prevent ordinary pose changes
  and misclassified gestures from stopping planning or overriding authored shots;
  retain checks for requested story actions, actors, timing and repeated scenes.
- Keep camera framing and static descriptions out of music-video action
  obligations. Use focused visual-prompt repairs when a draft changes or omits
  an assigned story action instead of copying a conflicting outline again.
  If bounded writer repairs still fail, compile the affected clip directly
  from its assigned source actions and retain the same validation checks.
  Identify source-compiled recovery in saved clip metadata and the console.
- Stop inserting the entire music-video project brief into each final H3
  visual prompt. Preserve shot-specific cast and setting anchors without
  reintroducing completed or future story actions after planning validation.
- Add a saved, opt-in **Use lyrics to guide visuals** control for Director
  music videos. Keep transcription, musical timing, soundtrack and assigned
  lip-sync independent of lyric meaning.
- Plan whole-song visual progression before detailed music-video clips, with
  bounded outlines, intentional reprises and focused repairs that retain good
  shots. Carry physical facts through cutaways without forcing the same action
  into every frame; check visual bodies separately from identity boilerplate.
- Treat music-outline similarity as a creative advisory. Repair only flagged
  beats, preserve the valid plan if that optional repair fails, and carry
  remaining variety notes into detailed writing. Camera treatment, recurring
  performance and persistent scene state do not alone invalidate a plan.
  Keep source-action, timeline and final native-prompt checks strict.
- Fix H3 reference identity aliases such as “the Kitten” versus “Kitten” and
  validate final picture ownership before rendering. Keep camera directions
  such as “wide shot” out of physical story-action obligations, and keep
  placeholder names from merging distinct performers.
- Skip irrelevant repeated-event scans during long-form Studio planning when
  the preceding source action does not explicitly request recurrence.
- Integrate an adapted WanGP 17 / MMGP 4 memory engine with opt-in allocator
  choices, generation-aware auto-tuning, local workload learning, RAM pinning,
  preload controls and compatible INT8 kernel selection. Keep conservative
  fallbacks and per-model memory guards.
- Reduce H3 conditioning and VAE overhead with a bounded CPU prompt cache,
  hardware-aware tiled decoding and corrected generation-device placement.
- Bound H3 video/audio input and output projections in token chunks, releasing
  FP32 embedding buffers before transformer blocks instead of retaining
  multi-gigabyte intermediates through long, high-resolution generations.
- Apply Attention Head Split to compatible H3 SLA inference, projecting and
  attending one group at a time while retaining reference/audio prefix
  protection and dense recovery. Compatible INT8 ConvRot weights also support
  grouped Triton projections; unsupported formats and active LoRAs retain their
  ordinary path. Grouped Q/K normalization uses smaller scratch chunks to
  avoid a large FP32 temporary on older PyTorch CUDA runtimes. Long compatible
  grouped-attention output
  projections reuse owned storage in token chunks instead of allocating
  another full-size output buffer.
- Add optional learned H3 VAE 2x video decoding in Studio and Director. Keep
  denoising at the chosen resolution, download the verified decoder only on
  selection, and convert decoded frames to CPU bytes in bounded chunks to
  avoid a full-video floating-point GPU allocation.
- Defer optional preprocessing and audio-support downloads until a selected
  workflow needs them. Add a manual developer test bench, memory comparisons
  and an optional controller for multiple machines.
- Improve Director H3 encoder selection for detected hardware, preserve
  multiline single-shot prompts and show the existing live generation preview
  in the active Director pipeline without a browser refresh or duplicate tile.
  Clicking or tapping Studio or Director previews toggles the information overlay;
  Director retains whole-project Stop, ETA and clip-to-clip preview preferences.
- Extend CUDA LLM device discovery timeouts and report actionable startup
  diagnostics. Improve dialogue word-budget repair and surface the last
  validation reason when enhancement cannot produce a valid exchange.
- Bound compatible attention/VAE intermediates, pair explicit device factories
  with scoped model placement, retain native quantization/fallback paths and
  update optional attention imports and CPU CI fixtures.
- Add verified Windows SSH setup receipts and bounded subprocess diagnostics
  that report failure causes without echoing command arguments.
- Apply measured H3 head-split advice per generation on eligible 12-GB / 32-GB
  machines while Auto owns that control. Share RAM/VRAM/resolution-aware window
  recommendations between Studio and Director, preserve manual choices and warn
  about very costly long native-1080p Pruned jobs.
- Improve long music-video planning with validated, resumable batches and focused
  repairs for repeated or incomplete shots. Keep native H3 reference images as
  identity/design guidance instead of silently making them opening stills.
- Repair empty H3 scene-transition tags and clip-local numbering of timed cuts
  before Director preflight, preserving scene action, timestamps and dialogue.
- Keep H3 music-video planning to one prompt per native clip. Reject unwanted
  sliding-window prompts during bounded planning repair, before their repeated
  shot numbers and restarted clocks can fail generation preflight.
- Assign requested music-video story actions to ordered clips before writing
  the shot prompts. Preserve the assigned actions through H3 compilation and
  reject a mounted opening before the requested climb, including independent
  cuts; retain these checks across checkpoints and clip regeneration.
- Retain Director's authored duration when fitting clips to native frame counts,
  retime local visual cues to the fitted clip, and preserve strict validation for
  manually edited prompts across save, resume and regeneration.
- Improve H3 speaker attribution for possessive listener references, bounded
  response cues and parenthesized voice IDs. Keep ambiguous speakers rejected
  and avoid duplicating voice markers in source fallbacks.
- Keep continuity instructions out of inferred cast names and distinguish an
  open palm from an action that opens an object. Prefer explicit spatial setup
  over identity descriptions when constructing short-film opening states.
- Preserve explicit Director speech/music prohibitions and original source
  actions independently of screenplay shortening. Keep authored clip endings,
  validate declared physical support/contact and transitions, and retain those
  contracts across save, resume and clip regeneration.
- Repair creative dialogue participant coverage and duration together. Compile
  missing native speaker markers locally only when wording and ownership are
  proven; keep unrelated duration labels out of the dialogue parser.
- Clear Director's streaming indicator when planning fails so a rejected plan
  cannot leave a completed writer looking busy indefinitely.
- Default new Director projects to H3 Fused 4-Step References when available,
  favor longer H3 clips with Auto cut speed, and return to reference/character
  setup after uploaded audio analysis.
- Organize enabled models under Video, Image and Audio with per-workflow groups,
  compact download icons, contextual names and an always-available Manage models
  action. Curate simpler video defaults and add a current-workflow Reset that
  preserves downloaded files.
- Remove Experimental from H3 Fused checkpoint labels and resolve the verified
  H3 VAE x2 asset in both Hugging Face download layouts and shared model roots.
- Add official Qwen Image 2.1 Turbo 7B as a separate image option with on-demand
  BF16/INT8 checkpoints, the published eight-step / CFG 1 recipe, reference
  editing and accurate output settings. Retain Qwen's model-license notice.

The October 13 Dev candidate passes CI, and later music-video planning checks
passed native preflight after the recorded repairs. Main promotion still awaits
final Director media review, a fresh silent short-film check and an idle update
smoke test; see the [current readiness record](docs/VALIDATION_V3.0.0.md#release-readiness--october-13).

## [2.6.0] - 2026-10-04

Live previews, community H3 checkpoint imports, more model workflows, long
reference timelines and clearer duration planning.

- Enable looping Tiny VAE video by default, preserving saved preview choices.
  Offer Off, Fast Frames and Tiny VAE still frames alongside live video
  inside Studio's generation card. Preserve progress, clip/window labels,
  playback pause, phone autoplay recovery and reconnect after refresh. Report
  selected-model support, use still previews for supported image models and
  keep preview failure/cleanup separate from generation and gallery outputs.
- Preview H3's predicted clean result during denoising rather than displaying
  noisy schedule latents until the final step. Preserve final sampling output.
- Import compatible community H3 BF16/FP16, scaled FP8, Comfy INT8 ConvRot,
  asymmetric W4A8 INT4 and supported GGUF checkpoints. Verify full/pruned
  architecture, native workflow, QKV order, quantization, sampling recipe and
  complete SHA-256 before registering Frames/References companion entries.
  Retain fused GGUF weights and native LoRA/AdaLN routing; reuse matching files.
- Support header-based INT8 descriptors, including Eros Max exports, mixed
  supported quantizations and compatible floating-point rotary buffers. Keep
  unknown formats/layouts and incomplete verification data blocked.
- Support DaSiWa H3 Hybrid v3 standard/Turbo recipes through verified checkpoint
  imports (#167). Remove the eight curated DaSiWa entries and their automatic
  visibility additions; users choose compatible files in the Model Browser.
  Preserve imported definitions and downloaded weights. Expand Singularity to
  paired Frames and References workflows using its existing checkpoint and recommended adapter.
- Use the configured dense Auto backend for DaSiWa H3; allow optional Sol Engine
  on supported DaSiWa/imported baked-Turbo checkpoints without changing their
  recipe or adding duplicate Turbo/PDD acceleration.
- Move LongCat Single/Multi to dedicated Avatar mode below References and before
  Extend. Add anchor/voice/speaker-region controls, workflow migration and input
  checks. Fix Multi identification and audio offsets; bound native passes and
  reserve activation memory with sequential guidance and shorter buffer lifetimes.
- Advance Frames control videos/masks and H3 timeline video/audio references
  through consecutive windows and independent clips. Account for overlap and
  trimmed tails, preserve source files and keep character/voice samples reusable.
- Follow the longest timeline reference video in Auto duration; update after
  replacement/removal and retain music/performance soundtrack precedence.
- Add Object / prop images and reusable Sound effect audio roles in Studio,
  enhancement and Director. Preserve object design separately from cast identity;
  guide generated effects in each window without replaying the exact waveform.
- Keep count fixed in Window duration mode and runtime fixed in Time mode.
  Update totals through the experimental 30s range and on experiment toggles;
  selecting Auto exits the experiment and restores automatic window sizing.
- Add H3 normalization-path and separate checkpoint/GPU memory guidance, with
  reference/history estimates, expandable uncertainty and the 14.4s recommended
  boundary. Assess the actual largest pass and avoid universal speed/OOM promises.
- Use native RMSNorm for ordinary H3 packed sequences through 75,000 rows (#152);
  retain bounded normalization above the threshold and explicit chunk overrides.
- Preserve eligible long locked physical actions in source-owned phases and let
  the writer supply camera coverage. Repair scoped failed cards, recover safe
  individual events and retain source/timing/ownership checks.
- Bound and batch semantic fidelity reviews, keep exact scoped evidence and
  make repair feedback name missing clauses. Improve optical versus physical
  action classification, actor/alias/contact ownership and global style handling.
- Reject unclosed authored speech before planning/generation and keep later
  entrances out of the reference fallback's opening composition.
- Add cancellation for controllable model, CivitAI and Hugging Face downloads,
  separate enable/download placement and preserve terminal cancellation status,
  retries and complete files. Never register partially downloaded checkpoints.
- Long-poll active download changes (#156), pause hidden-page updates and retain
  compatibility polling. Keep cancellation changes visible immediately.
- Navigate gallery thumbnails by asset identity, retain a clicked target through
  metadata/result changes and keep strip selection aligned. Prevent clipped
  gallery action menus and show server posters in video input controls.
- Add explicit LM Studio loaded-instance/unload controls with verification and
  busy-state checks. Report NVIDIA GPU compute activity rather than Windows 3D.
- Clear stale launcher readiness and only show Web UI links for valid captured
  URLs. Surface Windows App Control/Device Guard startup errors (#164); this does
  not establish trust for an interpreter blocked by Windows policy.
- Mark skipped/invalid generation tasks as failures rather than successful jobs.
  Retry supported INT8 shared-memory launch failures using smaller cached tiles.
- Pin MMGP 3.8.2, document Tiny VAE attribution and expand release regressions.
  Keep promptbench camera-repair sampling/reasoning experiments opt-in.

See [release notes](docs/RELEASE_NOTES_V2.6.0.md) and
[validation scope](docs/VALIDATION_V2.6.0.md).

## [2.5.0] - 2026-09-28

LoRA library and prompting improvements, immersive gallery playback, H3
window-timing fixes, and Windows 10 DLSS Frame Generation support.

- Show creator-derived LoRA titles and editable display names throughout the
  library and Studio/Director selectors. Preserve filenames, stable identities,
  selections and update tracking; distinguish versions and variants.
- Base LoRA age and New sorting on release/download information rather than
  mutable guide or metadata timestamps. Backfill available version titles and
  release dates without treating a metadata refresh as a new download.
- Save available creator guidance automatically on CivitAI/Hugging Face
  downloads. Supply selected LoRA guides and trigger words to prompt enhancement,
  including H3 Frames/References and Director; bound and isolate external notes
  from the user's scene. Keep manual AI guide generation available.
- Accept compatible flattened H3 LoRA module names using the actual model's
  targets. Preserve tensor values and reject ambiguous mappings or collisions.
- Add fullscreen gallery auto advance after one video play, a 1–10-second image
  duration, upward swipe transitions, and playback-aware fading of all viewer
  controls. Preserve manual navigation, pause, zoom and comparison behavior.
- Select 480-, 960- or 1920-pixel video posters for the displayed size and device
  density. Improve JPEG quality, avoid upscaling small sources, and version the
  cache so existing low-resolution previews regenerate as needed.
- Keep the Frames image picker mounted while the native picker is open so
  selected images reliably arrive, including after rerenders or same-file retry.
- Keep H3 Frames total duration, overlap and clean-tail boundaries consistent
  across enhancement, submission and runtime. Prevent three planned short
  windows becoming four through native-clip rounding (#160). Retain reviewed
  edits through harmless option refreshes and explain genuine stale-plan errors.
- Allow DLSS temporal upsampling on Windows 10 build 19041+ when the installed
  worker passes its capability probe. Retain RTX 40+, HAGS and driver checks;
  expose supported multipliers and add a Frame Generation-only installer that
  leaves the existing Neural Rendering installation alone.

See [release notes](docs/RELEASE_NOTES_V2.5.0.md) and
[validation scope](docs/VALIDATION_V2.5.0.md).

## [2.4.2] - 2026-09-27

Gallery audio reuse and visual clip trimming, plus Krea Identity Edit controls
and reference preparation fixes.

- Route gallery audio to compatible inputs in the active sidebar: soundtracks,
  voice samples, reference audio, Director music/dialogue, mixer tracks and
  YuE2 source songs. Respect visible inputs, capacity and existing upload rules.
- Add audio/video trim previews with waveforms or filmstrips, draggable and
  keyboard-accessible range handles, exact times, 3/5/10-second shortcuts,
  selection playback and timeline zoom. Save a separate excerpt or use the
  original full clip; preserve the source workspace and check destination
  availability before sending. Image/current-frame actions remain direct.
- Add Krea RAW/Turbo Identity Edit subject and scene likeness controls and
  grounding resolution, with per-model persistence, queue/preset serialization
  and output-settings restoration. Record the chosen controls in Media Info.
- Preserve Krea edit references at native aspect before grounding and fit
  reference latents to the output grid without stretching. Keep other models'
  preprocessing and explicit outpaint behavior unchanged.
- Normalize Turbo guidance to its actual value of zero and hide the ineffective
  control; retain RAW guidance. Validate identity settings before generation.

The Linux DLSS protocol-test portability fix was already published after
v2.4.1 and is included in this release's baseline.

See [release notes](docs/RELEASE_NOTES_V2.4.2.md) and
[validation scope](docs/VALIDATION_V2.4.2.md).

## [2.4.1] - 2026-09-25

Expanded Qwen Image 2.1 editing and acceleration, experimental Windows 10
DLSS finishing, and gallery reliability and media details.

- Add Qwen Image 2.1 control-image transfer, masked editing, LanPaint and
  outpainting, with prompt enhancement that understands the selected workflow.
  Add native 2K aspect presets and automatic aspect matching around 4.2 MP.
- Add managed Viggle Turbo v0.1 (4 steps), v0.2 (5 steps) and v0.2.1 (6 steps)
  profiles with the matching adapter, CFG and sampling schedule. Keep ordinary
  user LoRAs when changing profiles. Add optional reference KV caching within
  the available memory budget.
- Use the Qwen base recipe of 40 steps / CFG 4 for new defaults, preserving
  saved settings. Use capacity-aware VAE tiles with wider overlap to address
  a possible source of the lines/seams reported in #153; confirmation from the
  reporter is still needed. Accept an unset inpainting mode for normal image
  generation instead of rejecting it.
- Automatically select the H3 INT8 ConvRot video VAE for automatic VAE mode
  with an INT8 transformer. Preserve explicit choices and the FP16 path for
  other automatic formats; leave the audio VAE unchanged.
- Install pinned Comfy Kitchen support and integrate compatible H3/LTX2.x
  kernels on supported RTX 50 GPUs. Keep established kernels when unsupported
  or when the optional acceleration is unavailable.
- Add an opt-in Windows 10 DLSS backend for 1x neural enhancement and
  1.5x, 1.724x, 2x and 3x upscaling in Tools, Studio finishing and Media Flow.
  Isolate native workers, bound cleanup/cancellation, preserve video timing
  and audio, and pad/crop internal alignment without resizing the source.
  Reduce frame-processing copies and CPU overhead. Retain the Windows 11
  backend and its Frame Generation requirements.
- Fix gallery chronology while jobs run and overlapping refreshes or
  pagination complete. Preserve selection using folder-qualified media
  identity (#155).
- Save finishing metadata and expose measured dimensions, duration, frame
  rate/count, file size, timestamps, source, processing method, multiplier,
  before/after dimensions and frame rate, and processing time where recorded.
  Recover legacy information only when supported by saved data.
- Add confirmed upload deletion from gallery menus, constrain deletion to
  uploaded media and its matching sidecar, and reject inputs referenced by
  active jobs. Show errors and restore playback after unsuccessful deletion.

See [release notes](docs/RELEASE_NOTES_V2.4.1.md) and
[validation scope](docs/VALIDATION_V2.4.1.md).

## [2.4.0] - 2026-09-24

Immersive gallery viewing, Qwen Image 2.1 LoRA and memory improvements,
experimental H3 Singularity, and more control over prompt enhancement.

- Add **Settings → Integrations → Prompt Enhancement** controls for zero to
  five fidelity repair attempts, with one still the default. An optional
  **Generate even if fidelity checks fail** setting lets Enhance on generation
  use the saved draft after its repair attempts. Review warnings stay available;
  actual loading, cancellation, empty-draft, and generation failures are not
  bypassed. Automatic continuation is off by default.
- Include enabled, compatible Qwen image models, including **Qwen Image 2.1**,
  in Director's image selector. Honor each model's reference format, reference
  limit, and generation defaults when creating or rerunning start images.

- Reduce false camera-fidelity warnings during multi-window H3 enhancement
  by distinguishing a recurring person or prop from a later action actually
  happening early. Keep premature-action checks and direct repairs to the
  affected event card without rewriting valid neighboring windows.
  Preserve inline character notes and restrictions as context, and check
  individual source actions even when the AI writes a long staging description.
  Review paraphrases against exact, current visual evidence; retain genuine
  missing-action and ordering checks. Keep first-frame instructions at the
  opening, preserve continuous-shot coverage in fallback prompts, and carry
  the final action's resulting state into the next window.
  Recognize body-part descriptions and leading before/after clauses without
  losing checks on real handoffs or reversed action order. Clarify that opening
  and subsequent camera phases advance the action, and give explicitly recurring
  events context for showing distinct occasions.
  Let neighboring camera phases complete one source action while keeping other
  events and separate recurring occasions independent. Carry accepted visible
  action into the next window instead of treating an AI closing-state claim as
  proof that a pending action happened. Preserve explicit opening poses and keep
  instructions for a starting still out of later video action. Retain every
  assigned action when fallback shots group recurring and ordinary events.
- Scope Director music-performance instructions to the people actually shown
  in each shot. Narrative, dance, and scenery shots no longer inherit a list
  of singers and instrumentalists; visible performers retain their assigned
  vocal roles, instrumental gaps, and explicitly requested expressions.
  Remove the old injected boilerplate when recompiling saved music prompts.
- Add experimental H3 Singularity v1.3 References with its recommended
  LightX2V four-step Turbo LoRA, automatic downloads, and Studio/Director
  settings. The separate INT8 checkpoint preserves existing model choices.
  See [local testing instructions](docs/H3-Singularity.md).
- Fix Windows Face Refiner cleanup errors discarding completed work. Release
  mapped frame storage before cleanup and retry transient file locks without
  replacing the original processing error (#146).
- Fix API-key saving: retain real keys containing ellipses, recognize saved
  masked placeholders, wait for persistence, and keep the editor open with an
  error on failure. Save settings atomically and preserve the previous settings
  if saving fails (#143).
- Reduce Recast mask-composition memory use by processing one frame at a time,
  avoiding large whole-video temporary index arrays while preserving character
  colors, mapping priority, and overlap checks (#145).
- Repair malformed duplicate H3 dialogue markup in Director when structured
  dialogue supplies the exact lines and speakers, retaining the surrounding
  visual action. Preserve per-line dialogue language through planning and saved
  projects. When supplied audio drives a clip, keep its transcript as timing
  metadata without generating duplicate speech (#148).
- Send reference images to remote LLMs in streaming and non-streaming requests,
  with native Anthropic image formatting and clearer unsupported-image errors.
  Enhancement model overrides retain the selected provider and credentials
  (PR #136).
- Package the DramaBox speech and dialogue guides to remove missing-guide
  startup warnings while preserving their existing instructions (#140).
- Click gallery images to enlarge them, or browse images and videos in a
  viewer that enters native fullscreen where supported. Vertical swipes move
  the media with your finger and slide into the next item, with keyboard
  navigation and favorites. Heart and close controls float over the media;
  a single tap pauses or resumes video, revealing controls that fade during playback.
  Video and controls fit the visible screen as mobile browser toolbars change size.
  Keep the viewer's sound choice across clips without asking to unmute after each swipe.
  Prepare the next video during the swipe animation and retain the preview until
  its first frame is ready, avoiding a blank flash or second load at the handoff.
  Pinch to zoom fullscreen images, then drag to inspect details and reset to resume swiping.
  iPhone users can open Maestro from the Home Screen to browse without Safari's toolbar.
  Dismissing the Home Screen tip is remembered for later visits.
  Show cached first-frame video posters in the gallery and swipe previews,
  without requiring phones to decode videos before playback. Use an opaque
  iOS Home Screen status bar to keep its shading off the app header.
  Compare images with a before/after divider, using the active sidecar source
  by default or choosing other gallery and local images. Keep the sidecar
  collapsible on touch devices in landscape as well as portrait.
- H3 prompt enhancement treats a Music / performance timeline as the source
  of vocals and timing, skipping dialogue writing and word-count gates while
  retaining visual checks. Keep sustained performances across windows without
  contradictory silence instructions, camera-style notes becoming story events,
  or scene references being counted as characters.
- Gallery images, captured video frames, and full videos can now be sent to
  the active Studio or Director input, including references, Animate, video
  editing, and upscaling. The media menu names each available destination.
- Add a Qwen Image 2.1 filter to the CivitAI LoRA Browser and route CivitAI
  downloads and Hugging Face imports to its separate LoRA library. Selecting
  another model version uses that version's architecture for automatic placement.
- Support Qwen Image 2.1 LoRAs exported with fused feed-forward layers by
  AI Toolkit / ComfyUI, preserving their trained weights and strength instead
  of rejecting valid adapters as belonging to a different model.
- Qwen Image 2.1: prevent the encoder's grouped-query attention from forcing
  large FP32 attention allocations on Windows builds without native Flash
  Attention. Size the optional reference cache against available VRAM and
  recompute when needed, preserving all references and output dimensions.
  Release the cache before VAE decoding and allow cancellation between encoder layers.

## [2.3.0] - 2026-09-20

Qwen Image 2.1, a complete My Music training workflow, and more control over
music LoRAs. Includes all updates since v2.2.4.

- **Hotfix:** Fix Qwen Image 2.1's first-use download failing with a 404 for
  `Qwen3-VL-8B-Instruct/added_tokens.json` after an upstream asset move. Pin
  the complete processor export compatible with Maestro's Transformers
  version, also avoiding a tokenizer configuration error in the relocated
  files. Existing downloaded models are reused.
- Add **Qwen Image 2.1 7B** for image generation, editing with up to ten
  references, and transparent RGBA PNGs. Includes BF16/INT8 ConvRot downloads,
  model-specific enhancement guides, separate LoRA storage, MMGP offloading
  and tiled VAE execution. Enabled once in Model Visibility without changing
  the selected model. Qwen Research License restrictions are shown with it.
- YuE2 Instrumental now automatically uses Mothersuperior's instrumental AR
  LoRA at strength 1 with Melody and chords planning and an instrumental
  section prompt. Downloads the verified adapter on first use, pauses artist
  LoRAs for that job, and records the recipe in song metadata. Studio, queued
  jobs and Director music generation use the same instrumental path.
- Music LoRAs now use the familiar searchable checkbox list and selected-weight
  controls in Advanced. My Music's saved library has a persistent **Show in LoRA
  selector** toggle, so only shortlisted LoRAs appear there; listing a LoRA does
  not activate it. YuE2 supports experimental multi-LoRA mixes with independent
  strengths and triggers, weighted sound companions, queued settings and saved
  song metadata. Known v4/v9 tokenizer mixes are rejected; voice switching by
  song section is not guaranteed. Loading song settings restores music LoRAs.
- YuE2 songwriting and Music Style enhancement now emphasize the requested
  lead vocal and delivery, retaining explicit performer names and supplied
  training triggers instead of replacing them with generic timbre or album
  references. Distinguish the song's subject and production influences from
  its requested singer.
- Add opt-in **Auto** music training: prepare songs and suggested main-voice
  excerpts, train voice/sound then song style, and save the matched LoRA in one
  queued run. Set targets up front (100/200 by default), stop/resume saved work,
  and open either training stage afterward for further training or comparisons.
  The backend advances stages even with the browser closed; automatic excerpts
  remain marked unreviewed and check-only songs stay out of training.
- Simplify My Music training into a guided recordings → voice/sound → song
  style → test-song workflow. Carry the learned voice into the next stage,
  reopen existing style projects, and keep technical controls, alternate methods
  and older checkpoints in Expert settings. Clarify that lyrics are already
  included; optional word timing is a separate experiment. Preserve existing
  ranks, objectives and unfinished step targets when resuming.
- Move YuE2 music LoRA selection and strength into Advanced → LoRAs & presets,
  with an active badge and the automatically applied training trigger shown.
  Add searchable saved LoRAs and reversible Remove / Restore library controls;
  preserve trained weights, queued jobs, training projects and generated songs.
- My Music: separate author voice/sound adaptation from AR song-style training.
  Train a matched real-audio tokenizer and decoder with waveform supervision,
  compare original/before/after sound, then train AR with freshly prepared tokens.
  Save/resume paired checkpoints without changing previous styles. Clarify
  check-only recordings and add language-controlled song rescanning that keeps
  reviewed/manual clips; long-song transcription no longer inherits one opening
  language guess for the full track. Voice resemblance remains experimental.
- My Music: prepare full songs without supplying lyrics first. Separate vocals,
  transcribe timed words, preview detected voices, and suggest phrase-based
  excerpts. Review voice choices, lyrics, descriptions, vocal delivery and clip
  boundaries before creating an immutable training dataset. Whole-song held-out
  splits, cached stages and queue-aware cancellation preserve original audio and
  existing projects. New projects recommend v9; legacy projects keep their pair.
- My Music: import combined AI-Toolkit YuE2 adapters, with both musical and
  acoustic branches preserved. Fix music-style ZIP imports on Python 3.10.
- Add experimental joint music/audio training with matched checkpoints,
  resumable optimizer state, and fixed checkpoint auditions. Support matched v9
  tokenizer/decoder projects; existing v4 projects keep their original assets.
  Joint training can also refine a saved style, preserving its existing decoder
  and saving a baseline before training; original saved styles remain intact.
- Stop replaying old completion and failure notifications when opening Maestro
  or reconnecting to saved Studio/Director history. Active jobs still notify
  when they finish, and completed history no longer starts status polling.
- Add an opt-in **Allow 30s clips · Experimental** switch to Studio's H3
  Duration settings. Frames and References can use a single 719-frame pass
  (29.96 seconds at 24 fps), including queued enhancement and restored jobs.
  Auto keeps its existing GPU recommendations. Longer passes require more
  memory and time and may lose consistency; Animate retains its fixed window.

## [2.2.4] - 2026-09-18

Includes the full v2.2.0 feature release and v2.2.1–v2.2.3 fixes below, plus:

- Retry only flagged H3 window prompts while retaining the saved story schedule,
  dialogue, continuity boundaries, and all accepted window prompts. Supports
  Frames and Reference sequences, interactive Enhance and queued enhancement.
- Clarify prompt-review actions: generate the complete job with the saved draft,
  retry flagged windows then generate, or edit without starting generation.
  Full rewrites and generation from the original prompt live under Other options.
- Preserve retry progress across restarts and repeated review attempts. Reject
  stale repair requests when the source, references or timing have changed;
  older drafts need a fresh enhancement to enable targeted window repair.
- Fix the remaining silent-product prompt case from #115: logotype timelines
  stay visual directions, and silent-video instructions with duration/aspect
  qualifiers are recognized without discarding explicitly supplied dialogue.

## [2.2.3] - 2026-09-17

Includes the full v2.2.0 feature release and v2.2.1/v2.2.2 fixes below, plus:

- Fix H3 reference enhancement for scripted conversations: preserve named
  references in queued Enhance, retain dialogue introduced by a character's
  reaction, and correct invented voice-reference clauses from the actual uploads.
- Explain insufficient duration for exact dialogue before loading the writer.
  Avoid repeated attempts to shorten words that must remain unchanged.
- Allocate complete supplied conversations across windows before camera writing.
  Keep scene-wide directions out of the event clock, and let brief facial
  reactions share remaining time without squeezing speech or shortening physical
  actions and explicitly timed pauses. See [validation](docs/VALIDATION_H3_REFERENCE_DIALOGUE.md).
- Keep reported arrivals inside dialogue out of scene staging, and preserve
  visual prop movement and nonverbal sounds during speech cleanup.
- Fix false H3 camera-plan review warnings for imported colon-timed storyboards
  such as `0-3s: [ARRIVAL]`. Keep authored scenes together, distinguish revision
  comparisons from action-order requirements, and keep vehicle/prop notes and
  written logos out of the cast and dialogue maps.
- Preserve authored nonverbal sound cues in their own scene's audio instructions.
  Avoid rejecting otherwise valid camera plans because sounds such as a fizz or
  metallic clang, including continuing or fading cues, were not repeated in the
  visual action description; physical actions and chronology still require their
  own evidence.
- Check meaning before rejecting camera plans for low word overlap. A bounded,
  event-local review must quote the actual visual action before accepting a
  faithful paraphrase; real omissions still receive focused repair. Clean plans
  do not require an extra call. Keep `Only then` together when parsing actions.
- Improve imported-script continuation: carry the achieved scene state into the
  next window instead of replaying the preceding action. Keep explicitly separate
  still-image restrictions scoped to the starting frame, and distinguish a filmed
  subject's prop-holding hands from the camera operator's foreground hands.
- Reduce avoidable H3 enhancement calls: stop retrying solely for preferred
  dialogue density, copyedit overlong AI speech before requesting a full rewrite,
  and batch remaining per-turn shortening into one retry. Keep exact quotations,
  required topics, speaker ownership, and hard timing checks.
- Bound H3 RMSNorm temporary allocations for large reference sequences, addressing
  the first-step allocation failure in [#139](https://github.com/Blizaine/Maestro/issues/139).
  Preserve normalization precision, reference detail, and the existing VRAM budget.
  See [validation and limitations](docs/VALIDATION_H3_MEMORY_AND_LATENCY.md).

## [2.2.2] - 2026-09-16

Includes the full v2.2.0 feature release and v2.2.1 hotfix, plus:

- Reduce false H3 fidelity failures by separating writing instructions, speech
  topics and descriptive role phrases from required physical action. Preserve
  straight/curly quoted speech and its intended speaker, including unnamed roles.
- Keep useful shorter AI conversations after bounded repair instead of failing
  preferred minimum-word targets. Reallocate speaking time and copyedit only
  AI-written lines when needed; exact user quotes remain intact.
- Preserve conversational turn order and complete source-event schedules across
  windows, including continuing conversations and corrected window labels.
- Show accepted reviewed-draft retries in the queue immediately. Keep submission
  errors visible and leave mobile controls open when generation was not accepted.
- Carry Director vocal-activity evidence through planning and H3 compilation.
  Remove conflicting singing/open-mouth cues during instrumental passages and
  musician cutaways while respecting explicit performance requests.
- Recognize cached vision-projector aliases in the developer prompt bench,
  matching the normal loader after model-file renames.

Previously included in v2.2.1:

- Fixed false H3 enhancement review warnings for imported numbered shot lists.
  Preserve shot clocks, source order and camera settings; accept faithful
  descriptive paraphrases while retaining action, dialogue and timing checks.

- Unified adaptive Enhance for concepts and detailed scripts, with Enhance now,
  queued Enhance on generation, an opt-in default, saved source/draft review,
  phase-aware retries and restart-safe held jobs.
- Improved H3 dialogue classification, story timing, action/camera continuity,
  first-frame authority and local repairs; shared writing guidance in Director.
- Added YuE2 3B as the default music model, 48 kHz stereo generation, optional
  composition/score/source-song workflows, and remembered later model choices.
- Added My music (Experimental): data/lyric review, resumable personal-style
  and acoustic training, checkpoint auditions, reconstruction and style bundles.
- Added TaoMate's experimental three-step H3 Frames adapter preset.
- Added All folders gallery browsing/search and folder-qualified media actions;
  repaired startup hydration, refresh and repeated Editor-upload duplication.
- Restored model-aware music-video clip limits and added a remembered Director
  GPU cap. Cut Speed now honors negative values, musical cues and full-song
  coverage; −2 favors the fewest clips within the selected limit.
- Improved music-video reference identity, vocal/instrument ownership and
  timed percussion/section cues. Director shot edits save durably, and editing
  long prompts no longer jumps the sidebar out of view.
- Added 21:9 image generation, source/enhanced prompt metadata, and immediate
  image enhancement fixes; corrected multiline prompts, Z-Image VAE precision
  and live CivitAI architecture reloads.
- Added collapsed completed-job history and safer prompt review/retry controls.
- Prevented incompatible H3 PDD/audio-refinement settings, refined the H3
  residency fallback, improved Windows HTTP responsiveness, and added verified
  Linux CUDA llama-server selection/building and transcription fallback.
- Added a bounded local prompt bench with reproducible inputs and trace review.

See [release notes](docs/RELEASE_NOTES_V2.2.0.md) for feature details, issue status,
optional model terms and remaining hardware/quality limitations.

## [2.1.6] - 2026-09-11

- H3 and Viggle now pass the per-job transformer VRAM allowance to MMGP,
  reducing repeated weight streaming on profiles 2, 4, 4.5 and 5. Existing
  activation reserves, VAE/encoder budgets and manual preload settings remain
  in effect, and each job restores the base budget when it finishes.
- H3 Fused 4-Step Frames and References now allow 4–12 total steps, with 4
  still the default. Studio remembers the last selected or used step count
  per model across restarts, including when Pinokio assigns a different port.
- Reference name and type controls now expand beneath the selected thumbnail
  row instead of covering the prompt with a large dialog. Preview, replacement
  and audio options remain available; thumbnails reorder directly in the grid.
- Fixed H3 prompt enhancement treating compound production headings such as
  "Scene description", "Visual requirements" and "Final state" as speakers.
  Quoted and unquoted visual directions stay outside the dialogue duration
  budget; actual screenplay lines and their timing checks remain intact.
- Recognize production sections, Role A/B appearance definitions and titled
  time ranges in imported H3 briefs. Preserve complete timed action phases,
  cast identities and explicitly prohibited slow motion during adaptation.

See the [v2.1.6 release notes](docs/RELEASE_NOTES_V2.1.6.md) and
[validation record](docs/VALIDATION_V2.1.6.md).

## [2.1.5] - 2026-09-10

- Includes the post-v2.1.4 Viggle control-frame memory fix: bounded conversion
  and uint8 padding avoid full-window floating-point copies.
- Fixed INT8 fallback GEMMs using FP32 checkpoint scales to promote BF16/FP16
  activations. ConvRot inference compares the corrected native path with Triton
  on actual loaded weights and shapes, with cached decisions and memory checks.
- Improved H3 AI Faithful adaptation of detailed timed scripts: retain complete
  action phases, separate character/production notes from events and speech,
  preserve source order, relative timing, camera/action pairing and the ending.
- Removed destructive action/sound truncation from final H3 prompt compilation.
  Increased camera-writing response budgets and reject incomplete JSON instead
  of accepting a silently shortened draft. Exact dialogue remains checked.
- Fixed idle unloading during active or concurrent LLM calls and multi-pass
  enhancement, including validation, repair and window camera planning.
- Preserved stereo audio when muxing and joining H3 windows. CPU resampling now
  keeps torchaudio helper allocations off CUDA, including under MMGP defaults.
- Fixed Director H3 Seamless validation applying one native shot's limits to an
  entire multi-window timeline instead of its individual inference windows.
- Added revision-aware Auto performance migration that preserves manual choices,
  plus RAM/VRAM diagnostics and more accurate memory-error classification.
- Documented update behavior, performance comparisons and validation limits.

See the [v2.1.5 release notes](docs/RELEASE_NOTES_V2.1.5.md) and
[validation record](docs/VALIDATION_V2.1.5.md).

## [2.1.4] - 2026-09-09

- Reduced H3/Viggle VAE loading overhead by reading native checkpoint layouts
  without allocating reordered copies of decoder weights. Existing FP16 and
  INT8 ConvRot checkpoints remain supported.
- Matched WanGP's separate H3 video encoder/decoder memory phases. On GPUs
  with at least 10 GiB VRAM, the decoder stays resident during decoding and
  unloads when another stage starts; smaller cards retain profile streaming.
- Fixed memory profiles 3.5 and 4.5 skipping their base profile's budgets.
  Pinning/transfer variants and explicit preload settings remain respected.
- Consolidated the README's v2.1.0–v2.1.3 highlights into one cumulative
  v2.1.4 overview, including the new memory fixes and Animate trim/frame preview.

See the [v2.1.4 release notes](docs/RELEASE_NOTES_V2.1.4.md) and
[measured validation](docs/VALIDATION_V2.1.4.md). Decoder-stage benchmark gains
are not a claim about total generation time on every GPU.

## [2.1.3] - 2026-09-09

- Fixed corrupted non-English LLM output in Director and prompt enhancement.
  Streaming responses are decoded as UTF-8 without losing text at chunk or
  Unicode line boundaries; consolidated #96 into #110.
- Director now shows model-supported music-video shots before prompt review.
  Long H3 song sections are split instead of shortened, reviewed start images
  stay assigned, and Cut Speed is available during assisted setup (#84, #117).
- Saved start images and keyframes are checkpointed as they complete so a later
  image timeout does not leave the Dashboard without those inputs (#84).
- Failed generations release resources after inference frames unwind; manual
  model release also clears FlashVSR and registered post-processors (#79).
- Added NVFP4 activation-row alignment and a per-shape dequantized fallback for
  unsupported cuBLAS GEMM algorithms, while preserving other CUDA errors (#105).
- Fixed Linux llama-server library aliases and runtime library lookup. Incomplete
  cached installations are repaired automatically when the local LLM starts (#85).

See the [v2.1.3 release notes](docs/RELEASE_NOTES_V2.1.3.md) for details.

## [2.1.2] - 2026-09-09

- Fixed H3 Omni prompt enhancement failing with `name 're' is not defined` (#102).
- Kept quoted character descriptions, names, styles, and reference metadata out
  of H3 dialogue; preserved quotations inside existing dialogue tags.
- Honored music/style audio intent even when reference descriptions mention
  voices. Silent windows keep music without selecting voices for quoted labels.
- Routed malformed AI speaker output through validation and repair. Explicit
  music-only requests reject unwanted speech. Fixed postposed speaker attribution
  and validation of scenes with more speakers than saved character references;
  named guests no longer inherit the preceding saved character's identity.
- Replaced the personal-looking Yoda quotation in the speaker error with a
  generic example.
- Fixed uninitialized values in Blend setup and video-inpaint downscaling, and
  added a CI check for undefined Python names.

See the [v2.1.2 release notes](docs/RELEASE_NOTES_V2.1.2.md) for details.

## [2.1.1] - 2026-09-08

- Fixed underwritten H3 AI Creative conversations: each inadequate window gets
  an independent dialogue repair and a feedback retry, preserving successful
  repairs elsewhere. Explicit discussion lists are checked against spoken
  lines, including requested details, rather than visual descriptions alone.
- Corrected pronouns being counted as characters and matched unambiguous
  RefMod filenames to their natural character names throughout planning and
  Subject/voice compilation. Distinct RefMod versions remain separate.
- Made H3 plan warnings visible in the normal Studio prompt area, including
  mobile. Refresh preserves AI Creative/Faithful instead of reverting to Faithful.
- Corrected bug-report and contributor log paths to include the launcher script
  folder, and added a README guide to finding logs, older sessions, and terminal
  output when no log file exists (#118).

See the [v2.1.1 release notes](docs/RELEASE_NOTES_V2.1.1.md) for details.

## [2.1.0] - 2026-09-08

- Rebuilt Studio around compact reference inputs and a large prompt workspace.
  Resolution, Aspect, Duration and Advanced use compact controls; Recipes is
  grouped beside Resolution, Model Browser opens directly, and Generate retains
  its separate queue action. All themes and model-specific choices remain.
- Made prompt enhancement explicit: the magic button runs AI Faithful, with
  Creative in its menu. Results are editable before submission. Added image
  Faithful/Creative instructions and preserved reviewed H3/LTX window prompts.
- Improved AI Creative dialogue for conversations, tutorials and character
  interactions. Writing targets follow each window's duration at the shared
  2.8 words/second pace, with a 3 words/second maximum across all speakers.
  Sparse drafts get a focused writing retry; H3 supports up to six turns per
  window. Exact lines, brief-dialogue requests and explicit silence remain respected.
- Connected H3 multi-window Faithful/Creative planning to the same optional
  shared content guide as Studio enhancement. It loads only with Mature mode
  enabled, including chapter planning, per-window writing and retries.
- Added model-aligned Time sliders through five minutes, retained long presets,
  and displayed Auto's recommended duration. Fixed unstable prompt resizing,
  iPhone keyboard/scroll handling, overlapping controls and moving duration sliders.
- Combined Studio's media tabs, workflow selector, inputs and prompt into one
  scrolling area. Long prompts grow with their text; settings and Generate stay
  pinned, including in short windows. Typing keeps the active line visible.
- Refined clip popups with content-sized Resolution/Aspect lists and a compact
  Duration panel above its indicator. Auto stays visible in both tabs; dimmed
  Time controls switch to manual on interaction. Time uses a five-minute
  slider with 10m/15m/30m/60m/Custom presets. Window Length stays visible;
  overlap is collapsible in both Time and Window modes.
- Added active-count badges to Advanced section headings and anchored Advanced
  above its mobile button. Fixed LoRA guides appearing off-screen; long guides
  scroll and can be dismissed without closing their parent settings.
- Matched Director's Target Duration to Studio's Auto toggle and Time/Window
  controls. Restored H3 video LoRA strength sliders, repaired empty saved
  weights, and retained independent Image and multi-phase Video strengths.
- Simplified the mobile gallery header: centered Maestro branding/version,
  sidecar menu on the left, queue/settings on the right. The mode selector
  stays in the mobile sidecar instead of appearing in both headers.
- Added portable `.maestro.safetensors` characters with saved voice and selected
  PNG views, standard RefMod import, Hugging Face browsing, voice filters,
  clearer names, cached video thumbnails and mobile scrolling. Improved native
  image recovery and multi-character speaker matching. Saved characters now
  work in supported Image/Animate workflows and across Speech models.
- Added three-step Viggle Animate with control video and an edited frame from
  any source time. Optional Flux 2 Klein preparation replaces the character
  using a saved character/image and editable appearance instructions; preview,
  manual Image-mode editing, Apply & return and settings restoration are supported.
- Added H3 Voice Audio with one/two voice references, 45-second generations and
  five-minute assembly, speaker turns, conservative Whisper trimming and sound
  prompts. Shared dialogue pacing now defaults to 2.8 words/second with a maximum
  admission rate of 3. Fixed production prose and mixed dialogue formats being
  incorrectly counted as speech.
- Added H3 VDN Full/Pruned and eight-step presets, H3 video/batch outpainting,
  six-step audio-only refinement, and H3 Face Refiner for up to five tracked
  faces with saved-character mapping and automatic or gallery processing.
- Enabled experimental compatible character/style/concept LoRAs on H3 Fused
  4-Step while excluding incompatible acceleration/VDN/DoRA adapters.
- Added Media Flow batch finishing, RIFE 4.26 x3, optional DLSS 5 Neural Rendering
  and native DLSS Frame Generation with hardware-aware availability. Native
  DLSS has separate Windows 11/runtime requirements and remains unverified on
  the Windows 10 development machine.
- Fixed the H3 Extend model-switch React update loop and Director horizontal
  overflow. Improved mobile Model Browser layout and added manual URL LoRA
  destination selection with automatic suggestions. Expanded model, dialogue,
  character, media and UI regression coverage and shared model offloading.
- Fixed Windows ETA-history file handles remaining open and eager CUDA
  initialization when importing the Wan/SCAIL model stack for CPU validation.

See [complete v2.1.0 release notes](docs/RELEASE_NOTES_V2.1.0.md) for feature
details, compatibility limits and update instructions.

## [2.0.1] - 2026-09-04

Startup and duration planning: fixed the post-v2.0 black-screen regression
reported in GitHub issue #97. LTX Auto duration could synchronously feed its
recommended duration back into native window sizing until React reached its
maximum update depth. Single-window Auto plans now remain stable, while a real
long-form request moves directly to the model's safe long-window ceiling.
Frames and References still retain their efficient multi-window behavior.

Video Extend: duration, window-count, prompt-count, and runtime routing now use
one continuation-aware calculation. The source-tail overlap is treated as
context instead of new footage, so selecting one window produces one extension
rather than a full pass plus a tiny accidental second pass. The UI reports the
fresh footage contributed by the first pass and the stride of later passes.
The gallery's **Extend this video** action now opens the named Studio Extend
workflow and reliably populates its source-video tile instead of uploading the
clip behind a still-visible Frames panel.

H3 prompt integrity: AI Faithful extension no longer mistakes instructional
text containing a bare opening dialogue marker for one enormous spoken line.
Nested/malformed dialogue tags are bounded safely, Context-IR field names are
never inferred as speakers, and the actual user-authored source prompt—not a
previous enhanced Context-IR document—is used if Auto duration later expands a
single prompt into multiple windows.

Load Settings is now a complete workflow round trip rather than a prompt-only
shortcut. Studio restores Frames, References, Extend, Blend, Retake, Prompt
Edit, Inpaint, Outpaint, Repaint, Recast, image workflows, Music, Speech, Sound
Effects, Revoice, Mixer, Upscale, Film Grain, and their source assets and
controls. Director revisions reopen in Director and Editor exports reopen the
saved timeline project. Restoring one output also clears incompatible state
from the previously open recipe instead of silently carrying it forward.

Output metadata now retains the filenames and settings needed for those
round trips, including multi-file references, voice slots, masks, anchors,
blend controls, outpaint geometry, and post-processing parameters. Mixer
outputs receive their own restorable sidecars and appear in the gallery as soon
as they finish.

Gallery details now show active generation time for ordinary single-window
clips as well as multi-window sequences, excluding queue wait and model-load
time when that timing basis is available. Original Prompt has its own Copy
button alongside the generated/effective prompt.

Background Web Push now loads Maestro's persisted VAPID PEM as an explicit
signer instead of misreading the PEM text as raw DER. Completion, failure, and
queue alerts use an Apple-compatible public-domain subject and can once again reach
enrolled iPhone, iPad, and desktop devices; existing subscriptions remain
valid.

Release validation was expanded so the complete model/UI test suite runs in a
portable CPU CI environment. CUDA capability probing now also returns a safe
CPU sentinel instead of importing attention support through a nonexistent GPU.

## [2.0.0] - 2026-09-03

Editor: added a third top-level Maestro workspace beside Director and Studio.
The new non-destructive editor supports layered video, audio, and title tracks;
trim, split, duplicate, copy/paste, markers, undo/redo, snapping, track mute and
lock, clip speed/volume/opacity, fades and dissolves, title fonts, and draggable
canvas transforms. Projects save atomically per workspace and preserve export
history. The responsive layout moves its media browser and inspector into a
mobile-friendly panel without changing the desktop timeline. Export supports
project and delivery resolutions, configurable frame rates, H.264/H.265/AV1,
automatic hardware-encoder selection, audio mixing, and Maestro's universal
held/running queue.

Editor integration: media can be browsed across every Maestro workspace,
uploads, and favorites. Complete Director outputs can be expanded into their
individual generated shots on the timeline, with a Music Video's source song
placed on its own audio layer. A selected clip can be sent to the appropriate
Maestro Studio AI workflow and the finished result returns as a selectable take
at the same timeline position. Clip overlap is prevented within one track,
new visual layers stack in compositing order, removable tracks are supported,
and the preview uses source-sized transform bounds, alignment guides, and a
lightweight mobile playback path. Director productions now use their actual
first generated frame in the Editor media browser, 21:9 is available as an
Editor canvas, and iOS playback starts its media elements directly from the
user gesture so preview no longer degrades into low-frame-rate playback.

Studio navigation: replaced the crowded legacy mode bars with a compact
hierarchical workflow selector. Video now groups Create/Frames/Extend/Blend,
Retake/Edit Anything/Outpaint/Repaint/Recast, Upscale, and Finish without using
the reserved top-level Editor name. Image adds explicit New, Edit, Upscale, and
Outpaint workflows with model-aware inputs. Audio owns Music, Speech, Sound
Effects, and Revoice. Film Grain is available as a reusable Finish workflow for
any saved video, including Editor clips. The Director / Studio / Editor header,
version label, app icon, and responsive behavior are now shared consistently.

Long-form planning: Studio and Director now share one-window, Duration,
Windows, and Auto planning rather than requiring a separate multi-window
toggle. Duration presets cover 30 seconds through 60 minutes, exact timecodes
remain editable, and window-count controls expose the frequently used 1/2/3/4
pass cases directly. Presets are translated through the active model's real
window, overlap, and discard geometry, so the UI reports both the actual
runtime and pass count. Auto follows timed source media or explicit requested
lengths and otherwise estimates a bounded story duration from visible beats
and exact dialogue. Faithful and Creative AI planning let users either preserve
their authored event ledger or ask the LLM to expand a concept with new action
and dialogue. Long-form controls also cover compatible audio generation, while
individual music-model limits remain enforced.

Studio state now survives refreshes and restarts for the selected media mode,
workflow, model, prompt-planning mode, H3 optimizations, and Characters/H3
optimization disclosure panels. Video is explicitly separated into Frames for
text, first/last, keyframe, control-video, and soundtrack-driven workflows, and
References for H3 Omni identity/performance conditioning. Image Generate,
Transform, and Finish similarly narrow their model choices from the media the
user supplies.

MiniMax H3: added the native 768p tier, 21:9 canvases, and the Regenerate 2K
workflow. FL2VA and Ref2VA expose their corresponding Alibaba PAI eight-step
acceleration presets, including native PDD parallel-head loading and sampling.
Two optional experimental H3 Fused 4-Step entries bring Frames and References
workflows to one shared, revision-pinned 21 GB INT8 ConvRot checkpoint with its
Turbo, Mystic, and Ref2VA delta already baked in. The published four-evaluation
recipe is the default, Advanced can test 4-8 total steps, and the integrated SLA
sparse-attention path falls back safely to dense SDPA when its CUDA/Triton
kernel is unavailable. These entries appear in the model lists but never
replace a user's active model automatically.
Reference conditioning no longer promotes an Omni identity reference into an
implicit first frame. A new character library stores named image + voice pairs
or video references, recalls them into Studio and Director Omni jobs, and
automatically prepares reference videos within H3's per-clip and combined
duration limits. Named Omni characters now receive immutable Subject/Speaker
IDs with their own visual and voice media. Enhancement rejects placeholder,
duplicate, or phantom subjects and repairs dialogue back onto its explicitly
named speaker, preventing two-character voices and lines from being reversed.
The same binding now runs at generation time for manual prompts as well as
enhanced prompts: natural cues such as `Yoda says, "..."` are resolved against
the saved-character manifest, incorrect structured `(S#)` tags are repaired,
and ambiguous or phantom speakers stop with an actionable error instead of
silently swapping identities or voices. Manually authored Context-IR can also
place a `<d>...</d>` line after an adjacent, unambiguous named performance cue;
the runtime follows that short discourse chain without reverting to quote-order
guessing. Optional per-character background removal reduces identity-image
scene leakage without forcing the processed look on every reference. Improved
memory and reference preparation avoids needless high-resolution decoding
while retaining full-quality identity conditioning.

Long H3 Director casts now treat sequence-local `char_N` values as local slots
rather than project-global identities. The final compiler rebinds those slots
from each shot's actual visual identity, corrects evident screenplay-heading
typos before dialogue lock, and repairs the same defect in resumable legacy
plans. Synthetic dialogue-only duplicates are merged into the explicitly
attributed visible actor. Ref2VA identity-image contracts also require exactly
one physical instance unless the user requests clones, reject literal source-
image cutaways/backgrounds/reflections, and let the target shot control
wardrobe and lighting.

H3 planning and Director: long-form plans now use a causal story architecture,
character voice bibles, dialogue table reads, exact locked dialogue manifests,
conversation-aware shot packing, concrete opening/closing state, and official
MiniMax Context-IR conventions. Prompt enhancement uses structure-aware token
estimates instead of a false 512-token rejection, preserves visible quoted text
without treating it as speech, and compacts only prose that can be shortened
without losing dialogue or timing. Faithful Studio planning keeps the user's
event and dialogue schedule application-owned while the LLM supplies a bounded
cinematic treatment, preventing previous enhanced prompts, duplicate entrances,
or an uncertain model-authored schedule from replacing the source story.
Director and Studio report per-clip,
multi-window, and project ETAs with observed cache acceleration folded into
later estimates. A private local SQLite timing history learns from completed
runs with the same hardware, model, resolution, steps, LoRAs, and optimization
profile, improving future estimates without storing prompts or media paths.

Local LLMs: added Qwen3.8 27B Uncensored Q4_K_M with its vision projector,
model-aware reasoning tiers, quantized KV planning for 24 GB systems, and
separate thinking policies for creative work versus grammar-constrained
structured output. Prompt enhancement can use bounded deep thinking and records
reasoning/answer telemetry, while JSON and deterministic repair passes disable
thinking. The llama.cpp compatibility floor was raised for Qwen3.8's corrected
DeltaNet CUDA path without regressing v1.9.1's semantic-release to binary-
nightly resolution and cached-runtime reuse.

Notifications and remote access: added in-app completion alerts, optional
browser and host chimes, event preferences, an installable PWA, and encrypted
closed-app Web Push. Optional Tailscale Serve integration creates a private
HTTPS address inside each user's own tailnet, displays a QR code, and remembers
the selected Maestro backend port across restarts. Windows setup registers one
fixed on-demand route-restoration task so later opted-in Maestro starts recover
remote access without another UAC prompt. Dynamic ports remain the default for
users who never opt in, Maestro never enables public Funnel access, and an
existing unrelated Serve route is not overwritten.

Gallery workflow: the active card now follows the media being viewed or played,
and starting playback activates and unmutes that item. Expandable generation
details show model, resolution, seed, LoRAs, H3 optimization chips, effective
prompts, total scene duration, window count, per-window render times, and total
generation time. Search indexes these generation parameters, making queries
such as `Omni`, `Turbo`, `PDD`, or a LoRA name useful filters rather than merely
filename searches.

Launcher and polish: adopted the new orange Maestro icon, simplified Start and
LoRA-folder actions, removed the normal Classic UI entry points, and kept the
Pinokio launcher schema version independent from Maestro's application version.
The release also includes H3 continuation diagnostics, reference manifest and
Turbo update coverage, safer remote-access persistence, and expanded Editor,
Studio image, film-grain, character-library, and PDD regression tests. Final
hardening cleared the frontend lint backlog, fixed a hidden invalid image-hook
call and incomplete Director v2 clip metadata, and repaired a shipped LongCat
block-sparse attention indentation error found by the first-party compile pass.

## [1.9.1] - 2026-08-25

Local LLM hotfix: fixed fresh Windows installations failing prompt enhancement
when llama.cpp's latest semantic release contains a `nightly-tag.txt` pointer
instead of platform binaries. Maestro now follows that pointer to the referenced
binary nightly, verifies the required llama-server and CUDA runtime archives,
and falls back to a known-good binary build if current-release resolution is
unavailable. Existing cached llama-server installations remain untouched.

## [1.9.0] - 2026-08-19

Universal queue and Director recovery: Studio and Director now share a compact
top-bar queue with a live count, ordering, removal, pause, and start controls.
Studio's split Generate control can freeze a complete job in a held state
without immediately starting the GPU. Director saves a complete project
revision before rendering, restores it through Load Settings, and can place it
in a persistent asset-owning queue that survives restarts and executes projects
sequentially. Held, queued, running, cancelled, and resumed work use one
lifecycle contract, and queued work no longer creates blank gallery cards.

Director and MiniMax-Music3 reliability: soundtrack creation now reports live
progress inside Director. Music3 uses an optimized Qwen semantic path, reusable
non-growing KV caches, accelerated RVQ depth decoding, and capability-aware GPU
fallbacks. Its song writer follows the checkpoint's canonical bare section-tag
format and adapts lyric density and arrangement to the requested duration.
Director recursively repairs legacy mojibake while preserving valid Unicode;
MiniMax H3 enhancement retains requested spoken languages and grounds prompts
in attached frames. Duplicate nested H3 dialogue fields are normalized before
canonical validation instead of rejecting an otherwise valid project.

Checkpoint, LLM, and GPU compatibility: CivitAI checkpoint downloads are now
restricted to explicit supported base-model/architecture mappings and their
safetensors tensor layouts are verified before a model definition is
published. Existing incompatible registrations are quarantined without
deleting weights. Remote OpenAI-compatible LLMs have a separate credential,
receive standards-compliant model-aware payloads, preserve multimodal content,
and surface the endpoint's rejection detail. Cached llama.cpp runtimes remain
installed even when a binary reports build zero, preventing repeated llama and
CUDA archive downloads. The local server's output pipe is continuously drained
and its non-fatal Gemma 4 compatibility warning is not reported as a crash.
SCAIL-2 now uses Maestro's shared attention dispatcher, validates kernel
support at runtime, and falls back safely when a FlashAttention wheel does not
cover the active GPU.

Studio and interface polish: LoRA selection moved near the top of Advanced and
the CivitAI update tracker now follows the installed variant rather than the
first item in a release. The prompt editor grows with its content and supports
browser spellcheck. The gallery toolbar compacts and scrolls cleanly on narrow
screens. The footer uses an icon-only Advanced control plus separate Generate
and Queue actions. Fresh defaults exclude unreachable and mature-only models,
and disconnected file streams stop immediately instead of flooding the console
with repeated socket-send exceptions.

## [1.8.7.1] - 2026-08-17

MiniMax-Music3 GPU compatibility: Windows runtimes now probe whether an
importable FlashAttention wheel actually includes a kernel for the active GPU
before selecting it. Unsupported architectures automatically use SDPA instead,
and Update removes the known incompatible architecture-specific package from
affected legacy runtimes without disabling acceleration on supported cards.

## [1.8.7] - 2026-08-16

MiniMax H3 soundtrack workflows: Studio Omni now treats Music / Performance
timeline audio as an exact target soundtrack instead of a generative reference,
preserving its waveform while advancing the correct segment through every
sequence window. Selecting that intent adopts the source duration and enables
multi-window generation when needed without changing Voice or Style references.
Prompt-reference numbering is repaired after the target soundtrack is routed
out of the Omni manifest, and runtime logs show the exact audio window in use.

H3 continuation and model sharing: Studio Video Extend now preserves the
original clip, uses its audiovisual tail as native continuation context, and
generates the requested amount of new material instead of starting an unrelated
shot. All four Pruned and Full First / Last and Omni variants now select WanGP's
INT8 ConvRot or BF16 checkpoints consistently. Linked checkpoint aliases and
Qwen encoder layouts participate in readiness, download, storage, and deletion
accounting, while startup diagnostics report each component's source and the
transformer's actual quantization format.

Music-video synchronization: vocal-performance LTX-2.5 Director plans are
divided into native independent shots before prompt generation, and every
window receives its exact soundtrack segment and lip-sync contract. When Audio
Analysis provides a separated vocal stem, Maestro uses it only to condition
mouth motion while retaining the untouched song in the published video; the
same behavior applies to Dashboard regeneration. LTX-2.3 also restores its
audio-driven mode when a soundtrack survives a model switch or saved-settings
load, preventing it from silently generating unrelated audio.

## [1.8.6] - 2026-08-15

Director music-video reliability: MiniMax H3 Omni batches now use a
no-progress timeout instead of a fixed total-runtime limit, allowing long
soundtracks and large shot counts to continue as long as generation is still
advancing. LTX-2.5 music-video prompts now explicitly bind visible vocal
performance to the exact supplied soundtrack segment, including normal,
Seamless, and Dashboard-regenerated clips, improving lyric and mouth timing
without changing the proven LTX-2.3 path.

## [1.8.5.1] - 2026-08-15

Linux performance runtime: fixed the H3 high-performance upgrade repeatedly
restarting on Linux Mint and Ubuntu when SageAttention was compiled with a
CUDA 12.x host toolkit against Maestro's PyTorch CUDA 13 runtime. Linux now
installs pinned, prebuilt CUDA 13 SageAttention and FlashAttention wheels
without invoking the host CUDA compiler. These optional accelerators can fall
back to Sol/SDPA without blocking installation, while Maestro verifies the
required Python, PyTorch, CUDA, Triton, GPU-access, and compute-capability
contract before publishing the runtime-complete marker.

## [1.8.5] - 2026-08-14

MiniMax-Music3: added native local long-form stereo music generation from a
structured caption and section-tagged lyrics, with selectable 5-second to
5-minute runtimes and a two-minute default. The model uses staged single-GPU
offloading, pinned component downloads, complete-asset validation, and a
model-aware Studio editor. Its AI song writer now treats the selected duration
as a hard creative constraint, scaling lyric density, song structure,
arrangement, transitions, and instrumental space accordingly. Director Music
Video projects can generate their soundtrack with MiniMax-Music3 or ACE-Step.

Director flexibility: the image-model selector now includes an explicit
`None — no generated images` choice for every compatible video model. Auto
projects skip image planning and generation when it is selected, while Manual
projects can attach an optional image to any individual scene. A user-uploaded
main image remains the first-frame anchor for Seamless generation even without
an image generator, and H3 Omni continues to receive the supplied character,
location, image, and voice references for its clips. Director's aspect ratio,
resolution, workflow, and video/image model controls now appear before media
inputs and remain visible after audio analysis. The music and image upload
areas retain a consistent full-size presentation throughout setup instead of
collapsing after soundtrack analysis. Setup controls lock when prompt planning
begins; a pre-planning video-model change rebuilds clip timing while preserving
uploaded media and analysis. MiniMax H3 First / Last can now run as one native Seamless
Director timeline with motion and synchronized-audio overlap, exact H3 window
geometry, and one local prompt assigned to each actual generation pass.
MiniMax H3 Omni music videos now use the exact source-song timeline as target
audio conditioning for each native shot and preserve the pristine continuous
track in the joined result. Director status also replaces draft screenplay
durations with the model-adapted H3 clip schedule, preventing stale 20-second
estimates from appearing after the plan has been split below H3's native cap.
The persistent Director Advanced drawer now exposes Director-owned H3 Turbo,
Sol Engine, and First Block Cache controls, including managed Turbo checkpoint
selection and cache threshold/warmup tuning; it no longer displays unrelated
Studio-owned controls while Director mode is active. Director also hides the
inapplicable image/audio strength controls for MiniMax H3 and LTX-2.5 and
normalizes both conditioning strengths to their supported value of 1.0.

LTX long-form generation: increasing total duration once again expands the
native window toward the model ceiling before adding additional passes, unless
the user deliberately locks a shorter window. AI-planned LTX sequences now
treat every pass as an isolated generation request: Maestro repeats persistent
camera, speed, style, identity, location, lighting, audio, and continuity rules
while keeping each window's action local. Deterministic reinforcement protects
seamless one-take and open-ended motion requests from resets, invented cuts,
premature slowdown, or an unwanted ending.

Generation reliability: corrected LTX-2.5 continuation audio when a generated
tail is sample-major rather than channel-major, fixing failures after the first
window and malformed carried audio. Shared attention now normalizes an
otherwise-invalid BF16 mask / FP32 query combination, fixing LTX-2.5 jobs that
combine multiple reference images with reference audio. Component-folder
models verify every required asset before reporting that installation is
complete. MiniMax H3 Music Video planning now treats source-song vocals as
mapped driving audio instead of copying transcriptions into scripted dialogue;
pathological repeated refrains are bounded before LLM planning, and a truncated
generated dialogue tag can no longer prevent video jobs from being queued.
Regression coverage now spans the new music, Director, H3, LTX, and mixed-dtype
reference paths.

## [1.8.1] - 2026-08-13

MiniMax H3 model sharing: linked WanGP installations can now supply their
pruned FL2VA and Ref2VA rank-8 INT8 ConvRot transformers as load-compatible
alternatives to Maestro's scaled-FP8 exports. Maestro also resolves the shared
Qwen3-VL encoder variants from WanGP's folder layout, prefers an exact Maestro
asset when both exist, detects the checkpoint's QKV layout before loading, and
prints the source of every H3 component. Differently published VAE artifacts
remain separate rather than being treated as unsafe duplicates.

Account-free installation: Install no longer starts Pinokio's Hugging Face
device-login flow. Maestro's default managed models download anonymously from
public sources. A clearly labeled optional menu action remains available for
custom gated assets or higher download limits, and missing LTX-2.5 components
now report the relevant public-download checks instead of incorrectly telling
users that an account is required.

## [1.8.0] - 2026-08-13

LTX-2.5: added native local support for the official Distilled workflow with
synchronized audio and WanGP/MMGP memory management. The recommended model
runs the official eight-step base pass, learned latent upscaling, and
three-step full-resolution refinement, with persistent model reuse for faster
follow-up jobs. Optional Dev and NVFP4 variants are available through Settings
without crowding the default model list, and Advanced offers the fast video
decoder or optional NAD diffusion decoder.

Complete LTX workflows: LTX-2.5 supports text and image generation, first and
last frames, timed frame injection, soundtrack and control-video audio
conditioning, sliding-window continuation, synchronized native audio, and
compatible LTX-2/2.3 LoRAs from the existing shared LoRA library. The model is
available to compatible Music Video, Short Film, and seamless Director paths.
INT8 ConvRot LoRA application now preserves the native linear forwards instead
of producing noise, and loaded LTX-2.5 profiles remain resident between jobs.

LTX long-form generation: every LTX video family now shares an explicit
Multi-window Sequence workflow with single-pass, AI-planned, and exact manual
prompt modes. Maestro computes the real overlap/discard geometry, validates one
manual prompt per window before loading a model, expands an overall idea into
chronological window-local prompts, and displays the reviewed prompts in the
main editor. Full temporal prefix frames and matching audio history now carry
across LTX-2.5 windows without the distorted seam or motion stall seen in the
initial implementation.

Audio and saved-settings reliability: corrected generated-audio sample-rate
handling that could make H3 and LTX sound slowed down, repaired standalone
soundtrack routing for loaded sidecars, and made audio strength use the actual
backend parameter. Load Settings now restores LTX window mode and geometry,
LTX-2.5 decoder choice, H3 Turbo preset, Sol Engine, First Block Cache, text
encoder, and their associated tuning values instead of leaking the prior
clip's state.

Runtime and interface polish: compatible RTX 40- and 50-series systems now
receive the tested Python 3.11 / PyTorch 2.10 / CUDA 13 Sol-capable runtime
through the normal Install, Update, and Start actions. The Studio sidecar is
ordered as Duration, inputs or Omni references, H3 Optimizations, then
Multi-window Sequence. Install, update, reset, recovery, and startup checks
cover the new runtime and LTX-2.5 assets while retaining safe compatibility
fallbacks.

## [1.7.5] - 2026-08-11

MiniMax H3 performance controls: added an optional experimental Sol Engine
sparse-attention path for supported RTX 40- and 50-series GPUs. Studio now
groups Turbo, Sol Engine, and First Block Cache in one collapsible H3
Optimizations panel and allows the three accelerators to be used independently
or together. Unsupported Sol calls fail safely to the normal attention path,
the startup audit reports runtime readiness, and the first compilation is
cached for later generations.

Director optimization parity: H3 Director projects now expose the same Turbo
preset, Sol Engine, and First Block Cache controls as Studio. The selected
recipe and cache tuning are persisted with the project and applied consistently
to initial shots, Dashboard regeneration, repair, and resume. Projects saved by
older Maestro versions remain compatible and default the new options off.

Managed H3 Turbo presets: updated the default to the upstream v4-600 EMA LoRA
at six steps and strength 1.0, while retaining the earlier v1-500 preset as a
rollback choice. Managed assets are revision-pinned, size- and SHA-256-verified,
published atomically, and recorded with local receipts. A scheduled GitHub
workflow detects upstream repository changes and opens a review issue rather
than silently replacing a validated adapter.

Runtime and update reliability: the tested Python 3.11 / PyTorch 2.10 / CUDA
13 runtime is now the standard Install, Update, and Start path on compatible
RTX 40- and 50-series systems. Existing RTX 40 installs migrate automatically
to `env-sol` while retaining `env` as an emergency compatibility fallback; the
separate Sol Start and installer choices are no longer required. Interrupted
runtime and FlashAttention installs remain resumable, NVIDIA drivers older
than 580 are handled safely, and RTX 20/30 systems continue to use the existing
SageAttention path. Bundled Sol sources include pinned upstream provenance and
Apache-2.0 notices.

## [1.7.2] - 2026-08-11

H3 compatibility fixes: repaired legacy Director and uploaded-media frame
counts onto H3's native frame lattice without timeline drift. Fixed manual
First / Last multi-window prompts being repeated wholesale in every window,
and corrected mixed FP16/FP32 visual conditioning for H3 GGUF text encoders.

## [1.7.1] - 2026-08-10

MiniMax H3 memory stability: fixed a workload inversion where a full-duration
540p generation could retain too many transformer weights, use oversized
projection chunks, spill into Windows shared GPU memory, and eventually run
out of VRAM even though the corresponding 720p job completed normally. H3 now
blends its measured runtime-workspace requirement smoothly into the residency
budget as clip load approaches a full native window and uses allocation-safe
chunks for long sequences. The corrected policy was validated with Full and
Pruned checkpoints in First / Last and Omni workflows.

## [1.7.0] - 2026-08-10

MiniMax H3 native continuation: First / Last and Omni can now build long
multi-window sequences while carrying a configurable span of recent video
motion and matching stereo audio into the next window. Shared Studio controls
support total duration, one editable prompt per window, optional AI planning,
and independent hard-cut sequences. The sequence planner now uses a persistent
story ledger to assign actions, dialogue, camera coverage, sound, and concrete
handoffs once across the timeline instead of repeating or prematurely
completing them. Exact-duration assembly and saved runtime prompts keep the
result reproducible.

H3 source-media workflows: added multiple timed frame injection for FL2VA,
soundtrack- and control-audio-driven video, video-to-audio generation that
preserves the source pictures, and video-to-video editing over the whole frame,
inside a white mask, or outside a white mask with denoise and masking controls.
Ref2VA music and performance references now advance through the source timeline
across sequence clips instead of replaying the first segment, while reusable
voice references retain their intended behavior.

H3 memory and hardware support: window recommendations now account for the
checkpoint family, output resolution, and detected VRAM, expose the native
14.4-second ceiling, and allow durable per-combination overrides. Transformer
residency, activation workspace, streaming VAE decoding, system-RAM ceilings,
and pageable LoRA fallback were refined for Full and Pruned checkpoints. RTX 50
/ Blackwell systems now use a dedicated Python 3.11, PyTorch 2.10, CUDA 13
runtime with compatible acceleration kernels, automatic Update migration,
startup compatibility diagnostics, and a launcher repair action; earlier RTX
families retain the established runtime.

Interface and reliability: invalid H3 media, prompt counts, durations, and
sequence combinations fail before expensive model loading. Omni's mixed-media
picker no longer prevents valid audio selection on iOS, and file extensions are
used when mobile document providers report ambiguous MIME types. Output cards
now report active generation time in minutes and seconds without including
queue or model-loading time. Regression coverage was expanded across native
continuation, reference packing, audio offsets, frame injection, video editing,
memory policy, RTX 50 setup, and the shared multi-window interface.

## [1.6.5] - 2026-08-08

MiniMax H3 performance and memory: rebalanced transformer residency and
activation workspace, added bounded QKV/MLP processing, and made Studio and
Director choose native H3 window lengths from the selected resolution, model,
and detected GPU memory. The main resolution menu now uses an aligned
1280x704 consumer 720p tier, exposes 1080p as an experimental option with
shorter hardware-aware windows, and keeps the former 768p tier available for
saved settings and API compatibility without presenting it as the default.
Users can lock a manual window override, and an optional experimental First
Block Cache offers selectable speed/quality thresholds.

H3 Turbo and LoRAs: Turbo now runs on both Pruned 20B and Full 33B checkpoints
through automatic AdaLN adapter conversion. The managed preset uses six steps
and a default strength of 0.50 while remaining editable in Advanced and
Director settings. Full-model jobs that are unnecessarily expensive receive a
Pruned recommendation instead of a hard failure. The CivitAI browser now has
an H3 filter, and both CivitAI downloads and pasted Hugging Face H3 LoRA URLs
route to the shared MiniMax H3 LoRA folder. Required conversion support assets
are revision-pinned, verified, and atomically published before generation.

H3 long-form prompting: Studio can turn one long-video idea into a structured,
window-local storyboard. Each continuation receives its own complete
Context-IR prompt with stable subject and setting continuity but distinct
actions, dialogue, camera coverage, ambience, effects, and music. This keeps a
multi-window story from finishing and repeating in its first pass. Exact
generated prompts are saved with the job, remain editable before submission,
show the currently generating window, and expand to their full content without
nested scrollbars.

Director H3 execution: Director now uses the same model-specific resolution,
frame-grid, VRAM, and Turbo rules as Studio. It divides long scenes into valid
native shots before queueing, rejects unsafe runtime shrinkage, preserves one
native pass for Turbo shots, and supports per-LoRA strength controls. Prompt-
only independent shots receive self-contained world, cast, wardrobe, blocking,
dialogue, sound, and continuity anchors rather than rolling-window commands.

## [1.6.1] - 2026-08-06

MiniMax H3 Turbo: added the pinned Turbo adapter to the Full FL2VA and Ref2VA
LoRA catalogs as a managed first-use download. Full H3 models now expose an
experimental one-click Turbo mode that selects the adapter, sets six inference
steps, and starts at strength 0.70. The adapter remains visible in Advanced so
its strength can be tuned per generation, and the backend preserves that
user-selected value while preventing duplicate Turbo adapters. Turbo remains
hidden and rejected for incompatible Pruned H3 checkpoints.

## [1.6.0] - 2026-08-06

MiniMax H3 in Director: added model-aware bounded-shot workflows for both H3
families. FL2VA now powers story-generated short films with native 5-15 second
shot planning and start/end continuity when a scene is divided into multiple
parts. Ref2VA now supports music videos, uploaded-dialogue films, and
story-generated films using per-shot composition, character, location,
soundtrack, and voice-reference manifests. Dashboard repair and regeneration
rebuild the same inputs, while audio-driven projects condition each shot on its
exact source segment and retain one clean continuous soundtrack for the final
join.

MiniMax H3 Omni Reference: added the separate H3 Base Ref2VA checkpoint and an
ordered Studio reference workflow for images, videos, embedded video audio,
and standalone audio. References receive exact Picture/Video/Audio labels,
can be reordered by drag and drop, and retain optional role notes for Prompt
Enhance. The runtime follows the official reference packing, VAE conditioning,
shared audio/video timing, and target-only denoising path while sharing the
existing H3 conditioner and VAEs. Output-matched reference detail is the
consumer-GPU default, with the official maximum-detail preparation available.

H3 Omni prompting: added a dedicated six-section Prompt Enhance guide that
maps ordered reference labels to subjects, motion, voices, retained details,
dialogue, soundscape, and music without changing the working FL2VA Context-IR
workflow. Standalone audio can be explicitly used as a voice reference,
performance-driving/reused audio, or a sound and music style reference. Raw
prompts now receive automatic media relationships, voice references no longer
copy source speech by default, scene ambience and effects begin at the first
frame, and malformed local-LLM enhancements retry or fall back safely instead
of being truncated into an unusable prompt. Standard H3 and Omni Prompt
Enhance now validate that every user-written line survives verbatim inside an
H3 dialogue block and that vague discussion requests receive actual scripted
dialogue. Raw Omni prompts are compiled into full six-field Context-IR and
identity pictures are prevented from introducing their source background,
framing, pose, or an opening still. Both H3 enhancers now allocate short
dialogue inside duration-aware speech intervals, fill the opening and remainder
with active nonverbal action, and explicitly suppress voices, grunts, breathing,
and speech-like filler outside dialogue tags. Dialogue is no longer duplicated
as ordinary quoted text, and visual terms such as cinematic or epic no longer
cause an unrequested musical score.

MiniMax H3 model and memory options: the existing FL2VA and Ref2VA entries are
now clearly labeled as the recommended Pruned 20B variants, with optional Full
33B entries for both workflows. Advanced settings can select the recommended
NVFP4-AWQ Qwen3-VL encoder or lower-RAM GGUF Q2/Q4, Quanto INT8, and BF16
alternatives. H3 now probes full versus pruned checkpoints at load time,
restores ConvRot layouts where needed, splits fused Q/K/V projections for
streaming, and profiles the Qwen language and vision towers independently.

MiniMax H3 Turbo LoRA: added the optional LarryVRH low-step adapter for Full
33B FL2VA/Ref2VA models with true 4/6/8-evaluation sampling and independent
video/audio schedules. Fixed active LoRAs bypassing the Full model's ConvRot
activation math and corrected fused-QKV adapter splitting, which previously
produced colorful tiled noise even though the same Full model worked without
the adapter. Incompatible Pruned 20B selections are rejected before loading.

H3 Omni video-reference memory: fixed Match Output references being silently
expanded to a 768-pixel short edge even for 480p/544p output. Reference video
area is now bounded to the requested canvas, long packed projections are
chunked, and video-reference jobs reserve dedicated attention workspace and
reload an already-resident profile when it was loaded with too much transformer
weight on the GPU. This substantially reduces first-denoise VRAM peaks while
keeping Maximum Detail available as an explicit high-memory option.

H3 Studio timing and continuation: Ref2VA/Omni is now limited to its native
single-shot maximum of 345 frames (14.375 seconds at 24 FPS), with incompatible
sliding-window controls hidden and rejected by the backend. FL2VA/First & Last
uses the same 345-frame native window but can continue longer Studio timelines
by feeding each completed window's final frame into the next. One-frame overlap
is removed during assembly, the optional end image is reserved for the final
window, and joined video and audio are trimmed to the exact requested duration.
Portrait, landscape, square, and automatic aspect-ratio selections now remain
native throughout the H3 pipeline.

Director planning and dialogue reliability: model selection is now filtered by
the capabilities required by each Director workflow, preventing image-only,
control-only, fixed-length, or native-audio-output models from being routed into
incompatible jobs. H3 story planning can omit unnecessary image generation,
retains project/world, wardrobe, blocking, and location context in every
independent shot, and compiles locked screenplay dialogue into stable speaker
IDs and native H3 dialogue blocks. Duration-aware shot coalescing permits
multi-speaker exchanges and internal camera changes while preserving complete
lines, and deterministic repair paths recover incomplete local-LLM plans without
silently changing, moving, duplicating, or truncating scripted dialogue.

Interface and diagnostics: simplified H3 model names distinguish First & Last
from Omni while explaining recommended Pruned 20B versus optional Full 33B
weights. Native audio-output badges are no longer presented as audio-input
support, Turbo LoRA compatibility is identified before generation, and
successful high-frequency system-stat polling is filtered from the console
without hiding errors or meaningful API activity. Saved Director jobs whose
process disappeared are now reported as interrupted instead of missing.

## [1.5.5] - 2026-08-04

MiniMax H3: added native local H3 Base FL2VA generation for text, first-frame,
and first/last-frame video with synchronized 32 kHz stereo audio. The initial
integration supports approximately 5-15 second output at 24 FPS across native,
portrait, square, and lower-VRAM resolutions, with revision-pinned automatic
provisioning of the compact scaled-FP8 transformer, NVFP4 Qwen3-VL conditioner,
video/audio VAEs, tokenizer, and processor assets. Ref2VA reference-video/audio
conditioning and hosted 2K regeneration remain outside this initial release.

H3 prompting: added a model-specific local Context-IR Prompt Enhance workflow
with the required multimodal-description, soundscape, music, stable speaker-ID,
and dialogue-tag syntax. Vague discussion requests can be converted into short,
duration-aware scripts; supplied dialogue remains verbatim; and unused time is
assigned to silent visible action to reduce invented speech. H3 enhancement now
bypasses the generic cinematic enhancer and remains one native timeline rather
than receiving sliding-window paragraph instructions.

H3 runtime reliability: corrected compact Qwen3-VL prompt conditioning,
row-scaled INT8 embedding loading, NVFP4 scale application, and causal attention.
Fixed mixed-dtype MMGP profiling and start-frame CPU/CUDA mismatches. Added
bounded activation chunking, explicit transformer working-memory reservation,
and dtype locks so the large packed audio/video sequence can stream on consumer
GPUs without exhausting memory before denoising. Expanded model-free and runtime
regressions for prompt conditioning, quantization, keyframes, scheduling, native
audio, activation memory, and Context-IR formatting.

SCAIL-2 Recast: improved continuous multi-character shots by detecting cast
transitions and supplying late-arriving identities through hidden pre-roll
conditioning instead of publishing artificial visible cuts. Recast assembly
now verifies every generation segment and preserves the exact source timeline.

## [1.5.0] - 2026-08-02

SCAIL-2 editing: rebuilt Recast around native replacement conditioning with
automatic reference isolation, face-detail conditioning, optional official
relighting, bystander preservation, and VRAM-aware 480p/512p/704p profiles.
Added stable color-mapped replacement for up to five people and shot-aware
SAM3 tracking so identities are reacquired and correctly routed across camera
cuts, close-ups, wide shots, and group shots. Added Repaint as a first-class,
shot-aware Edit mode that preserves the source timeline and audio while
changing characters, objects, or scene styling.

LTX-2.3 editing: rebuilt Outpaint around the official In/Outpainting IC-LoRA
and mask-preserving source conditioning, including bounded seam blending,
marker-spill cleanup, accurate canvas geometry, and model-correct sampling.
Multi-scene sources are now split at camera cuts, processed independently,
and reassembled at the exact original length with source audio. Retake now
supports distilled and two-stage LTX-2.3 pipelines. This resolves #28 and #37.

Krea 2: added RAW and Turbo Identity Edit v1.2 models with Qwen3-VL vision
conditioning, instruction editing, inpainting/outpainting, background removal,
and multi-reference support. Added current Diffusers/Kohya LoRA and GGUF
compatibility, a dedicated CivitAI/My LoRAs Krea 2 filter, accurate companion-
weight readiness checks, and default visibility for all four Krea 2 models.
This resolves #35 and #43.

Studio and reliability: model visibility now persists server-side across
Pinokio ports and restarts; newly installed CivitAI checkpoints appear without
a restart; control-video motion is independent of generated, uploaded, or
source audio; Temporal Depth assets are provisioned and verified on demand;
and Voice Reference is enabled independently of experimental features.
Director no longer duplicates single-clip outputs, SCAIL-2 LoRA phases are
normalized correctly, and installed apps survive early GPU-detection failures.
This resolves #19, #36, and #40.

## [1.4.0] - 2026-07-20

Storage and library management: added the Storage Manager with usage
analytics, safe workspace/pipeline/LoRA deletion, duplicate detection and
reclamation across linked installs, and opt-in linked-copy removal through the
Windows Recycle Bin. LoRA views now show sizes, download/release dates, age
chips, and newest-first sorting; CivitAI browsing is cached to reduce repeated
requests and rate-limit pressure.

Director workflow: reference-free runs now create and persist a shared visual
anchor before generating shot images. The Dashboard gained a server-owned,
cancelable repair workflow that skips valid work, survives browser reloads,
resumes interrupted batches, and rejoins completed clips. Fixed missing
thumbnails and clip mappings, generated start images not reaching video jobs,
repairs stopping after one item, and unsafe rejoin of missing or stale media.

Music-video timing: Dashboard reruns now use the same model FPS, frame lattice,
carried frame schedule, and audio window as the original Director run. Rejoin
also preserves the planned source-audio origin while retaining one continuous
soundtrack, fixing shortened replacement clips, cumulative lip-sync drift, and
leading-silence offsets without reintroducing audible clip-boundary artifacts.

Reliability and safety: job cancellation is terminal and race-safe, pipeline
state writes and output ownership are deterministic, and failed media joins
clean up partial files. Model/LoRA downloads now validate complete payloads and
archives before atomic publication, prevent concurrent destination writes, and
offer clearer progress and retry states. Restored expanded Director minor-
content scanning, fixed conditional React hook crashes, tightened NVIDIA-only
launcher gating, and enabled Python regression tests on both public branches.

## [1.3.3] - 2026-07-17

Recast tracking resilience (cocktailpeanut's second report). When the
replace target left the scene mid-clip, or was absent from frame 0,
SAM3's propagation crashed the whole job with "No points are provided".
The mask driver now anchors on a frame where the keyword actually
detects, propagates both directions, and re-anchors past a mid-video
tracking collapse, keeping all masks produced so far; absent-target
frames get empty masks (original footage passes through). Also clamps
the batched grounding chunk window to the video length (latent upstream
IndexError exposed by re-anchored propagation). Both root bugs are
inherited from upstream WanGP's SAM3 tree.

## [1.3.2] - 2026-07-17

Community-report round. Fixed: the first Recast on a fresh install
crashed with "SAM3.1 checkpoint not found" (the masking pre-step runs
before the model download that carries the detector; it now fetches it
on first use); downloaded badges lied for weight-aliased models
(SCAIL-2 Fast, Z-Image ControlNets) because the checker iterated the
alias string character by character - resolution is now recursive and
also counts weight modules and bundled LoRAs; deleting a finetune
leaves shared base weights in place for its siblings; SCAIL-2's
image-reference mask falls back to broader keywords when the configured
phrase matches nothing. New: the download icon in Settings -> System ->
Enabled Models is a real button that pre-downloads everything a model
needs (GPU-free, progress in the banner) via the new
/api/v1/models/{type}/download endpoint.

## [1.3.1] - 2026-07-17

Fix #20: a stale local Hugging Face token made HF reject public files
with 401 ("OAuth token signature verification failed"), surfacing as
"Repository Not Found" for the SCAIL-2 checkpoint. All model-download
paths now retry anonymously when the token is rejected; valid tokens
are still tried first so gated repos keep working. Also hides Recast's
inert resolution/window controls (the endpoint pins SCAIL-2's native
operating point).

## [1.3.0] - 2026-07-17

SCAIL-2 character animation, ported from upstream WanGP v12.3 onto
Maestro's engine with the SAM3 "Magic Mask" stack. Added: SCAIL-2 14B
and SCAIL-2 14B Fast (bundled lightx2v distill, 6 steps, ~13x faster)
as default-enabled Video models; the Recast sub-mode in the Edit tab
(replace a person in a video with a reference character, automatic
keyword-driven masking, preview, scene and audio preserved); a Control
Video input tile for guide-driven models; and a "use current frame as
reference" button on gallery videos. Hardened through field testing:
model-default hydration plus server-side operating guards (sliding
windows, source-fps follow capped at 30, audio remux, true duration
math), a SCAIL-2-aware VRAM budget (in-context tokens), GPU-serialized
Recast detection, and mode-scoped model selection and validation. See
the [README Updates section](README.md#updates).

## [1.2.8] - 2026-07-16

Fix #16: the My LoRAs library view only walked Maestro's own loras
folder while the guide scan and Studio selectors already enumerated
Linked Model Folders. The installed-LoRAs endpoint now uses the scan's
enumeration (primary + linked roots, deduped, mirror-joined sidecars/
guides) and entries carry a Linked badge in the browser.

## [1.2.7] - 2026-07-16

Fix #17, the second domino behind #15 on Linked Model Folder installs:
the internal gemma folder v1.2.6 creates for the text-encoder weight
shadowed the linked install's complete folder for locate_folder, so
the tokenizer load crashed (sentencepiece 'not a string'). The
downloader now completes a partial target folder even when a linked
root holds the full set (self-healing, ~40MB once), and locate_folder
gained required_files so the gemma tokenizer lookups skip folders
without an actual tokenizer inside.

## [1.2.6] - 2026-07-16

Fix #15: on Linked Model Folder installs, text encoders (Gemma 13GB,
Qwen 8B) re-downloaded on EVERY generation and then crashed the load.
download_file moved the weight toward a folder that was never created
(the linked install had satisfied the tokenizer download read-only),
and shutil.move to a nonexistent directory renames the file to the
folder's own name - invisible to the locator forever after. The folder
is now created before the move, the misnamed leftover is cleaned up
automatically (existing victims self-heal), and a missing text encoder
raises a clear error instead of 'Loading Text Encoder None' plus a
TypeError two layers deeper.

## [1.2.5] - 2026-07-16

UI delivery hardening after a community black-screen report: MIME
types for the module bundle are forced server-side (Python reads them
from the Windows registry, which some machines have hijacked to
text/plain - browsers silently refuse module scripts served that way);
a boot watchdog replaces any silent load failure with a diagnostic
page after 10 seconds; and the /classic link works with or without
the trailing slash (the printed banner URL was a 404).

## [1.2.4] - 2026-07-15

Director art-style lock: a vision pass names the reference's medium
once per run and the validated lead sentence ("Maintain the same ...
art style.") is prepended to every image prompt deterministically at
generation time - trailing "preserve the art style" anchors provably
did nothing. Photographic references skip the prefix. Also: motion-
blur/speed-line language is stripped from start-frame prompts in code
(planner energy language leaked into stills), and the performer is
anchored to the reference image so the image model stops inventing a
new design for the star. See the
[README Updates section](README.md#updates).

## [1.2.3] - 2026-07-15

Community-driven round. Added: an Uploads view in the workspace
switcher (browse + reuse uploaded media), a manual model-unload button
in the System panel, and collapsible model families with whole-family
toggles (#14). Fixed: Director Stop aborts the in-flight clip instead
of letting it finish (#12); the Director composer auto-grows upward
(#11); stylized reference images keep their art style; instruction-
example content no longer bleeds into prompts (the dragon) and
user-specified locations are binding; speaker identification actually
runs now (checkpoints auto-download ungated) with music-tuned
clustering; the music Load Settings pencil restores caption, song
description, and the correct audio sub-tab. Changed: a page refresh
starts clean instead of restoring every edit (reverses v1.2.0
save-as-you-type restore; in-session mode-switch persistence stays).
See the [README Updates section](README.md#updates).

## [1.2.2] - 2026-07-14

Director "Analyzing" hang fix for smaller GPUs: the generation model's
VRAM is released before audio analysis loads the vocal separator and
Whisper (Windows' CUDA sysmem fallback made the overflow look like a
silent hang rather than an OOM). Also ships an int8 quanto variant of
the ACE-Step XL SFT transformer (5.5 GB vs 10 GB) so int8-quantized
installs download and load half the model.

## [1.2.1] - 2026-07-14

Fix for existing installs updating to v1.2.0: the enabled-models
whitelist stored in the browser never re-read the shipped defaults, so
the new ACE-Step XL SFT entries stayed hidden and the music default
stayed on Turbo. The curated defaults list is now versioned - new
entries merge into existing installs exactly once - and installs still
on the old music default follow it to XL SFT LM_4B with the model's
recommended settings applied.

## [1.2.0] - 2026-07-14

Two features: light themes (Ivory / Daylight / Pearl as daylight
variants of the three theme families) behind a Dark / Light / Auto
appearance mode that follows the OS, with a large legibility pass so
every status color works on paper; and ACE-Step v1.5 XL SFT, the
premium CFG music model, first shipped anywhere - consolidated weights
hosted at Blizaine/Maestro-Models, a new APG classifier-free guidance
sampling path, and set as the default music model.

Fixes: the vllm LM engine was silently disabled on Windows by a faulty
triton probe (song planning now dramatically faster); LM sampling
defaults now hydrate into the UI (temperature was stuck at 1.0);
Director planning crash on same-sized reference images + false OOM
popup; truncated song durations in the gallery (atomic audio writes);
edits persist as you type and the lyrics prompt survives refresh; new
ACE-Step models classify under Music. See the
[README Updates section](README.md#updates).

## [1.1.3] - 2026-07-12

Fixes: Director-mode start-image thumbnails no longer broken (uploads
endpoint falls back to output-workspace resolution, repairing existing
sidecars too); two-phase "a;b" LoRA multipliers accepted for
user-selected LoRAs on LTX-2 two-stage models (validation now uses the
model's phase capability instead of the request's guidance_phases);
Director LoRA selector uses theme-stable indicator colors so CivitAI
recommendations read green instead of amber on Golden Hour.

## [1.1.2] - 2026-07-12

Director dashboard repair arc: Re-join uses the real concat API with the
source song overlaid; clip reruns generate as a single window at full
planned length (a legacy 129-frame sliding-window default fragmented them
and kept only the first ~5s, breaking rejoin alignment and lip sync);
reruns record the final cumulative save; gallery refreshes after
dashboard actions. Verified end to end on a real 10-clip music video
(rejoined output sample-exact at 150.00s against the 150.00s song).

## [1.1.1] - 2026-07-12

Fixes: Director clip reruns keep the music video's soundtrack (sliced to
the clip's window); dashboard missing-count and Re-join repaired for
multi-clip runs (existing pipeline files backfilled on load); ACE-Step LM
runaway progress display corrected (generation was fine, the counter was
not); Auto-Tune now assigns audio its own memory profile so 12 GB+ cards
get the fast LM decoder instead of the legacy fallback. See the
[README Updates section](README.md#updates).

## [1.1.0] - 2026-07-10

See the [Updates section of the README](README.md#updates) for the
user-facing summary. Highlights: Linked Model Folders (reuse checkpoints
and LoRAs from other installs, read-only), Krea 2 models (Raw + Turbo),
10Eros v1.4 + Reference Pipeline toggle, the LTX-2 Dev quality fix
(leaked euler_ancestral sampler), working STG slider, Load Settings
pencil fix, theme contrast fix (#7), sticky NSFW toggles, and the UI
version badge backed by the repo-root VERSION file.

## [1.0.0] - 2026-07-08 - first public release

Initial public release of Maestro: a local AI video, image, and music studio
built on the [Wan2GP](https://github.com/deepbeepmeep/Wan2GP) pipeline.

### Highlights

- **Studio mode** — manual generation across Video (Frames / Multi-Shot /
  Extend / Blend sub-modes, each with its own isolated working set), Image,
  and Audio. Unified media-driven Inputs panel: drop images/audio/video onto
  tiles and the pipeline (start/end frame, injected keyframes, soundtrack,
  control video, references) is selected automatically.
- **Director mode** — describe a music video or short film and a local LLM
  plans it end-to-end: writes the song (ACE-Step 1.5), analyzes the audio,
  plans per-clip prompts, and renders the full video. Multi-pass planning
  with JSON-grammar-constrained output for reliability on small local LLMs.
- **Music mode** — ACE-Step v1.5 XL music generation with an LLM song-writer
  (describe → Style + Lyrics, editable guide).
- **Edit modes** — Retake (regenerate a time region), Inpaint (SAM 3.1
  text-driven segmentation), Restyle, and Edit Anything (IC-LoRA).
- **Tools** — FlashVSR DiT video upscaling (2x/3x/4x, chunked for long
  videos) and SeedVC revoice with background preservation, usable on any
  gallery or uploaded clip.
- **Voice** — TTS voice cloning, per-speaker voice references, ID-LoRA voice
  identity preservation (experimental), cross-clip voice consistency.
- **Hardware auto-tune** — detects GPU/VRAM/RAM on first launch and picks a
  performance profile; OOM recovery banner with one-click fix.
- **LoRA management** — CivitAI browser with per-LoRA auto-generated prompt
  guides, weight recommendations, and per-checkpoint enhance guides.
- **100% local** — no telemetry, no accounts, no cloud dependency. Optional
  external LLM APIs are opt-in and off by default.

### Requirements

NVIDIA GPU (6GB+ VRAM; 24GB recommended for the full experience), Windows or
Linux, installed via [Pinokio](https://pinokio.computer). Models download on
first use per model (the default set is ~30GB; the full collection exceeds
300GB).
