# Maestro v4.4.0

Available on **Main and Dev**. Choose **Update** in Maestro's Pinokio launcher.

## Bring in audio and video from the web

Use the link button next to supported media inputs. Maestro can inspect direct
media URLs and eligible public links from YouTube, X, Vimeo and Instagram Reels.

- Preview a range, then import it or keep the full clip. Choose video and audio,
  video only, or audio only where the source and destination support it.
- Save video at the source resolution or choose a smaller resolution for a
  reference or control input.
- Use the 3- and 5-second shortcuts and save a clip straight to Character
  Library. You can also use the clip's audio as the character's voice reference.

The Gallery's audio player shows a spectrum that moves with playback for
music, speech and sound effects.

## Qwen4 local writers

Under **Settings → Integrations → LLM Model**, choose an experimental local
Qwen4 35B A3B writer for Director or Studio Prompt Enhancer.

- Kitani's Uncensored GGUF has a tuned 32K profile for 24 GB GPUs.
- WanGP Auto and Low VRAM offer 64K context. The 8–12 GB path uses CPU experts
  to reduce GPU memory pressure. Auto can use DFlash2 on compatible hardware.

The profiles download their required assets on first use. See the
[local LLM guide](LLM-runtime.md) for hardware and disk requirements.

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

[Full changelog](../CHANGELOG.md#440) · [Update history](UPDATE_HISTORY.md)
