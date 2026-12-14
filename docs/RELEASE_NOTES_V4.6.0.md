# Maestro v4.6.0

**Released December 14, 2026**

When Maestro is idle, choose **Update** in its Pinokio launcher, then start Maestro.

**Local installation requires Windows or Linux with an NVIDIA GPU.**
Maestro v4.6.0 does not support native macOS installation. From a Mac,
use a [browser](TAILSCALE_REMOTE_ACCESS.md) or [MCP client](Agent-Access.md)
to connect to a supported workstation running Maestro.

## Review storage before deleting a model

Choose **Delete** in model settings or the Storage dashboard to see what
would be removed. Maestro lists affected installed models and the space that
can be reclaimed locally. Cancel to keep the files. If the affected files
change, review the new list before confirming. Linked installations stay
read-only.

ACE Music now reports its local model size. Deleting its weights preserves
the runtime, settings and songs. Unload ACE first if it is still resident.

## Reliability fixes

- Director music videos distinguish clip-local times from song offsets,
  respect explicit requests for an uninterrupted take and keep repeated
  actions in the correct clips.
- Imported H3 checkpoints use the registered model family for prompt
  enhancement, reference handling and Director planning. H3 recognizes more
  speech cues and distinguishes a tagged listener from the speaker.
- H3 planning requests structured output from compatible remote writers and
  retries without that format when a provider rejects it. Image descriptions
  require an image-capable writer and use the selected image.
- FLUX.2 and pi-FLUX.2 retain their packed NVFP4 scales. HiDream O1 retries
  leave the on-disk compiler cache intact. Media Flow can finish a video
  while the Windows gallery is reading the original.
- Linux installers use refreshed WGP wheel checksums. The UI build can
  continue if an optional kernel download fails. On Linux, Agent Access
  finds Pinokio in both npm layouts and detects stale process registrations
  after a reboot.
- The Windows launcher identifies more application-control blocks and
  provides recovery guidance. Windows still requires trusted binaries.
  A block in Pinokio's shared Miniforge setup needs an upstream fix.

Thanks to @lordgault, @glenndav, @gezerui888 and @sharp777-code for
contributing patches and regression cases.

## Listen while ACE Music generates

In **Studio → Audio → Music**, choose **ACE Music V1 Flash (Experimental)**.
ACE Music requires Windows x64 with an NVIDIA CUDA GPU. Review the linked
model terms on the host workstation. After acceptance, Maestro downloads the
runtime and weights on first use.

1. Describe the song and choose **Write Song**, or enter a music caption
   and lyrics yourself. Select **Instrumental** for music without vocals.
2. Pick a duration from 5 seconds to 10 minutes. The default is one minute.
3. Choose **Generate**, then **Play preview** when the first audio arrives.
   **Keep take** ends the render and saves the audio generated so far.

For faster retries, ACE stays loaded between songs. Another local GPU model,
including a writer used between takes, can reclaim the VRAM. Use the system
monitor to unload ACE manually. The next song then starts with a fresh load.

**Director** can generate and preview an ACE track for a music video.
**MCP** agents can select ACE explicitly and get guidance for writing a caption
and lyrics. The combined limit is 4,096 characters.

## Generate and edit with Ideogram 4.6 Dev INT8

Select **Ideogram 4.6 Dev INT8 (Experimental)** in Studio Image. It uses
12 steps and supports multiple reference images and masked edits. It shares
the gated text encoder, tokenizer and decoder with FP8. If this is your first
Ideogram 4.6 install, grant access on Hugging Face and connect the approved
account in Pinokio. The INT8 transformer downloads separately.

## Try H3 reference compression

In **Video → References**, select **H3 Full** and open **Advanced**.
Enable **Compress references** to reduce the visual data processed during
denoising. The optional CodecOPSD adapter downloads on first use. Audio
references retain their original conditioning.

Compression defaults to off. Use dense attention with Turbo and First Block
Cache disabled. Compare fine detail with compression off. The time spent on
setup can outweigh denoising savings on short clips.

## Other changes

- The WanGP Qwen4 profiles use an updated runtime for long prompts and
  follow-up turns, with separate kernel versions for CUDA 12.8 and 13.0.
- In Frames, the three input tiles have matching dimensions. Soundtrack and
  Control video each have a URL import button inside the tile.
