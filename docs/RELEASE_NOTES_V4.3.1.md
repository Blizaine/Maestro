# Maestro v4.3.1

Released December 2, 2026 on Main and Dev. Choose **Update** in Maestro's
Pinokio launcher to get the release.

## Studio image generation

- **Ming Image 0.2 Design** offers higher canvas presets. **2K** selects the
  largest supported canvas for the chosen aspect ratio. The overlapping **1K**
  entry was removed from the resolution menu. Single-reference edits use a
  native 1K pass and resize to the selected output.
- **Ideogram 4.0** gets a larger prompt enhancement budget and structured
  output from the local writer. If the caption is cut off, Maestro retries
  from your original brief with room to finish.

## Civitai Model Browser

- Browse Video, Image, and Audio bases from **All base models**, then narrow
  the list using a base model or **Compatible with** your current model.
- Import compatible MiniMax H3 Image, Ming Image Design, Ideogram 4.0,
  and LTX-2.5 weights. Supported music imports include ACE-Step LoRAs
  and YuE2 Artist bundles. Maestro checks the file format and the target
  architecture before installation.

## Windows startup

Maestro checks the creation time of the registered Agent Access backend.
It can recover a stale registration after Windows reuses a process ID
and still protects an active instance. [Issue #261](https://github.com/Blizaine/Maestro/issues/261)

[Full changelog](../CHANGELOG.md#431--2026-12-02) · [Update history](UPDATE_HISTORY.md)
