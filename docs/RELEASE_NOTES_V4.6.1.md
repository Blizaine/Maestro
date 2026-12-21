# Maestro v4.6.1

**Released December 21, 2026**

When Maestro is idle, choose **Update** in its Pinokio launcher, then start Maestro.
Local generation requires Windows or Linux with an NVIDIA GPU. Mac users can
connect to a supported workstation through a [browser](TAILSCALE_REMOTE_ACCESS.md)
or an [MCP client](Agent-Access.md).

## Music and speech

- **ACE Music V1 Flash** on Windows now verifies the repackaged CLI download
  and checks the executable before installation. The CLI runs with its own
  Python settings. If your download failed, update and retry. Keep existing
  model files and working installations.
- **ACE-Step** lets you type or clear the key and language. Numeric controls
  such as BPM keep their numeric values.
- **Qwen3 TTS and Chatterbox** use the appropriate language and speaker
  defaults. Chatterbox and IndexTTS2 load with Maestro's pinned dependencies.
  H3 Voice pacing has been adjusted. Check longer passages for missed or
  repeated words before using them in a final cut.

## Director

- **Rejoin** selects a timing option supported by the installed FFmpeg.
  If joining failed, retry with the existing clips. A failed replacement
  leaves the previous export intact. H3 reference extraction also uses
  the compatible timing option.
- **Continuity** keeps established facts when a character steps off camera
  during a continuous shot. New or changed facts still require visible evidence.
- **H3 PTD RefAsymOPD** restores its eight-step recipe and video/audio flow
  shifts when Director prepares, resumes or retries a clip.

## H3 and Face Refiner

- **pi-H3 DWD** loads the trained projections when the base and DWD
  checkpoints supply different weight formats for the same layers.
- **Distilled Qwen3-VL 4B** loads its quantized H3 text embeddings correctly.
- **Face Refiner** softens the visible edges of tight crops in close-ups.

Thanks to [@glenndav](https://github.com/glenndav) for the contributions in
[#173](https://github.com/Blizaine/Maestro/pull/173),
[#280](https://github.com/Blizaine/Maestro/pull/280),
[#282](https://github.com/Blizaine/Maestro/pull/282) and
[#284](https://github.com/Blizaine/Maestro/pull/284).

[Detailed changes and issue links](../CHANGELOG.md#461--2026-12-21) · [Previous release](RELEASE_NOTES_V4.6.0.md)
