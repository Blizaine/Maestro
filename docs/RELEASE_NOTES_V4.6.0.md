# Maestro v4.6.0

**Dev preview · December 11, 2026**

On a Dev installation, choose **Update** in Pinokio and start Maestro.

## Listen while ACE Music generates

In **Studio → Audio → Music**, choose **ACE Music V1 Flash (Experimental)**.
This preview supports Windows x64 with an NVIDIA CUDA GPU. Review the linked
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
