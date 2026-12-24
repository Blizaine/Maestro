# Third-party notices

This file supplements the license files distributed with Maestro and is not
an exhaustive replacement for dependency-specific notices in installed Python
or JavaScript packages.

## FlashVSR+ Turbo

Maestro's FlashVSR+ Turbo scheduler and hybrid attention port adapt the
official **OpenImagingLab/FlashVSR_Plus** project, licensed under Apache-2.0,
and the matching streaming integration in **deepbeepmeep/WanGP** commit
`9905f0df941e5ec7b0c80e32555d3a61fe415726`. WanGP-derived changes retain the
license at `app/LICENSES/WanGP-Community-2.0.txt`; Apache-2.0 applies to the
FlashVSR+ source portions. The Apache license text is available at
https://www.apache.org/licenses/LICENSE-2.0.

The Plus Turbo transformer, conditioning projection, TCDecoder, and optional
Wan VAE are downloaded on demand from
`ruchangyao/FlashVSR_plus`, pinned to revision
`46b79520946ac67dec94d1566490690953c7debc`. Their sizes and LFS SHA-256
identities are recorded in `app/postprocessing/flashvsr/wgp_bridge.py`. The
Plus prompt tensor is pinned to official code commit
`b548a2cc2c929d3d4676f2973abe27876ec4dee7` and checked against its Git blob
SHA-1 before it is saved. The FlashVSR+ model files are not bundled; their
upstream model terms remain applicable.

- FlashVSR+ source: https://github.com/OpenImagingLab/FlashVSR_Plus/tree/b548a2cc2c929d3d4676f2973abe27876ec4dee7
- WanGP source: https://github.com/deepbeepmeep/WanGP/tree/9905f0df941e5ec7b0c80e32555d3a61fe415726
- Plus Turbo checkpoints: https://huggingface.co/ruchangyao/FlashVSR_plus/tree/46b79520946ac67dec94d1566490690953c7debc

## FastVideo FastH3 V2

The experimental native VSA-H3 routing, pooled compression semantics and
eight-step DMD sampling integration follow **hao-ai-lab/FastVideo**, revision
`d4f144581d6882d5bceb288ca13d767c054ca041`, licensed under Apache-2.0.
The upstream license is preserved in `app/LICENSES/FastVideo-Apache-2.0.txt`.
Maestro supplies its own MMGP adapter, forward kernel and application controls.
Source: https://github.com/hao-ai-lab/FastVideo/tree/d4f144581d6882d5bceb288ca13d767c054ca041

FastVideo/FastVideo-FastH3-Comfy weights are downloaded on demand, not bundled.
The MiniMax Model License and component terms remain applicable. This integration
uses the T2AV V2 student, not the separate OmniRef PDD checkpoint.

## Wan2GP v12.71 media and H3 integrations

The VDN attention implementation, H3 dialogue Whisper boundary alignment,
DLSS native-worker adapter, offload registry, and optional DLSS installer are adapted from **deepbeepmeep/Wan2GP**, commit
`1e1dd2757f24923f008593d9d4ec09062234be20` (5 September 2026).
H3 grouped mask conditioning, outpaint margin quantization, audio refinement,
audio-only generation, and RIFE temporal interpolation also incorporate work
from this revision. Maestro-specific queue, API, and React integration is local.

The upstream WanGP Community License 2.0 covering these contributions is
preserved in `app/LICENSES/WanGP-Community-2.0.txt`. This notice does not replace
licenses applicable to older Maestro components or model weights.

- Source: https://github.com/deepbeepmeep/Wan2GP/tree/1e1dd2757f24923f008593d9d4ec09062234be20
- VDN weights: https://huggingface.co/DeepBeepMeep/MiniMax-H3/tree/304d34f7751f8ba9ca0eb55d5d10044234cdbfe2
- Native worker source and licenses: https://github.com/DeepBeepMeep/dlss5-visual-enhancer

Native DLSS binaries are not distributed in this repository. The optional
installer preserves their bundled notices and verifies pinned checksums.
The neural-rendering runtime includes community-modified, unsigned
NVIDIA-derived components outside the official NVIDIA SDK distribution.
See `docs/DLSS5.md` for installation requirements and the explicit installer
acknowledgment. NVIDIA, ReShade, RenoDX and model licenses remain applicable
to their respective files.

## Viggle Animate

Maestro's Viggle conditioning and integration adapt **deepbeepmeep/Wan2GP**
v12.72, commit `057f9ecab9ad57dfbec9768b2daf7a4426ce986c`, under the WanGP
Community License 2.0 preserved at `app/LICENSES/WanGP-Community-2.0.txt`.
This includes fixed-prompt reference ordering, control-window slicing and the
rank-8 affine compatibility map. Model assets are downloaded on demand from
`DeepBeepMeep/MiniMax-H3`, revision `fa7ed035f21d341439d4dd763a020fc4a2482c43`.
The dedicated Viggle weights retain their upstream MiniMax H3 Community model
terms; they are not bundled in Maestro.

Sources: https://huggingface.co/Viggle/Viggle-Animate and
https://github.com/deepbeepmeep/Wan2GP/tree/057f9ecab9ad57dfbec9768b2daf7a4426ce986c/models/minimax_h3

## H3 Face Refiner

Maestro's H3 Face Refiner also adapts the face detection, identity tracking,
crop preparation, stitch-back and refinement schedule from Wan2GP commit
`1e1dd2757f24923f008593d9d4ec09062234be20`. The face module is derived from
**Carasibana/ComfyUI-H3-FaceRefine** commit
`79a97ce5ee4b393ce26313bd1280b706fe8b4f2c`; its MIT license is preserved at
`app/postprocessing/h3_face_refiner/LICENSE.upstream`. WanGP's adaptation is
covered by the WanGP Community License noted above. Ultralytics is an external
AGPL-3.0 dependency. InsightFace model weights and H3/LightX2V weights retain
their respective upstream model terms; model weights are downloaded on demand.

Source: https://github.com/deepbeepmeep/Wan2GP/tree/1e1dd2757f24923f008593d9d4ec09062234be20/postprocessing/h3_face_refiner

## MiniMax H3 Sol Engine

Maestro's optional H3 Sol Engine includes adapted Apache-2.0-licensed source
from the following projects:

- **NVlabs/Sana Sol-Attn**, pinned to commit
  `46031940ba8af5d18054217e571149579424c0b1`.
  Source: https://github.com/NVlabs/Sana/tree/46031940ba8af5d18054217e571149579424c0b1/techniques/sparse_backends/sol_attn
- **Saganaki22/ComfyUI-sol-attn**, pinned to release `v0.5.2` / commit
  `e2fc225` for the optimized INT8-QK path.
  Source: https://github.com/Saganaki22/ComfyUI-sol-attn/tree/e2fc225

The applicable Apache License 2.0 text is distributed at
`app/shared/sol_attn/saganaki/LICENSE`. Adapted source files retain SPDX
license identifiers and upstream attribution.

## MiniMax H3 SLA sparse attention

Maestro's optional H3 SLA backend adapts MIT-licensed implementation work
from **PlagueKind/ComfyUI-PlagueKind-Nodes-only-sparse**, pinned to commit
`fd26ffb89dee294ca740a59632e5b3423b9a9d2a`. That implementation adapts
Apache-2.0-licensed SLA utilities and kernels from **ModelTC/LightX2V**.

- Source: https://github.com/ethanfel/ComfyUI-PlagueKind-Nodes-only-sparse/tree/fd26ffb89dee294ca740a59632e5b3423b9a9d2a
- LightX2V source: https://github.com/ModelTC/LightX2V
- The MIT license text is distributed at
  `app/models/minimax_h3/SLA_LICENSE.txt`.
- The Apache License 2.0 text covering the adapted LightX2V portions is
  distributed at `app/shared/sol_attn/saganaki/LICENSE`.

## Experimental Windows 10 direct DLSS backend

The optional Windows 10 integration calls the native ABI of **lisitskyaa/ComfyUI-DLSS5-NR**
v0.3.1, pinned to commit `41dcdfa593cb61b6a98c65bb8ed27606260bb598`.
Its MIT-licensed bridge/caller libraries are obtained by an explicit installer;
they are not bundled in Maestro's source. Maestro's worker follows its native
parameter and channel-order contracts, with separate process isolation.

- Source: https://github.com/lisitskyaa/ComfyUI-DLSS5-NR/tree/41dcdfa593cb61b6a98c65bb8ed27606260bb598
- MIT text: `app/LICENSES/ComfyUI-DLSS5-NR-MIT.txt`.
- Upstream third-party notices, including NIGos optical-flow attribution:
  `app/LICENSES/ComfyUI-DLSS5-NR-THIRD-PARTY.md`.
- `app/scripts/install_dlss5_direct.py` pins package and extracted-file hashes.

The separate SR worker comes from the same WanGP DLSS worker release already
used by the Windows 11 integration. Its included DLSS5-Feeder license is
installed alongside it. NVIDIA-derived SR and modified unsigned NR runtime
binaries retain their own terms; the bridge's MIT license grants no rights in
NVIDIA software. Driver NGX and optical-flow libraries are loaded from the
installed driver and are not redistributed. See `docs/DLSS5.md` for the explicit
opt-in and experimental limitations.

The explicit installer obtains the NVIDIA-derived runtime assets from these
community-hosted **RankFTW/rhi-repo** release archives:

- Modified NR: [dlssnr-310.8.SF-v2](https://github.com/RankFTW/rhi-repo/releases/download/dlssnr-310.8.SF-v2/nvngx_dlssnr_310.8.SF-v2.zip).
  Archive SHA-256: `1da35941894994eb087e017577829e492454e9bae3a6a9397027069ceb74955c`.
- SR: [dlss-310.8.0](https://github.com/RankFTW/rhi-repo/releases/download/dlss-310.8.0/nvngx_dlss_310.8.0.zip).
  Archive SHA-256: `fb481660f7e952b87f91760e3afd7f9dc14cd2c3361b470e948d6346e4323009`.

These pinned archives contain no separate license or notice file. They are
runtime downloads, not source assets redistributed in Maestro; neither this
attribution nor the bridge's MIT license grants a license to NVIDIA software.

## Tiny VAE generation previews

The optional generation-preview integration adapts Wan2GP's live previews,
contributed by **GOvEy1nw**, from revision
`b8b18f8114e432eea8f3d7e853a51dd91fa99571`.

- Upstream preview integration: https://github.com/deepbeepmeep/Wan2GP/tree/b8b18f8114e432eea8f3d7e853a51dd91fa99571
- **madebyollin/taesd** and **madebyollin/taehv** decoder implementations retain
  their MIT licenses in `app/shared/tinyvae/LICENSES/taesd-MIT.txt` and
  `app/shared/tinyvae/LICENSES/taehv-MIT.txt`.
- The H3 approximate decoder's Apache-2.0 license text is distributed in
  `app/shared/tinyvae/LICENSES/taeh3-Apache-2.0.txt`; its pinned weight source is
  **Kijai/MiniMax-H3-TAE**.
- Decoder weight download identities and SHA-256 values are recorded in
  `app/shared/tinyvae/decoders.json`; revision-pinned upstream reference sources
  are recorded in `app/shared/tinyvae/sources.json`.

Decoder weights download on demand and are not redistributed in this source
repository. Their source/model terms remain separate from Maestro's application
license. See `docs/Generation-preview.md` for support and behavior.

## DaSiWa and imported community checkpoints

DaSiWa checkpoints are user-selected imports rather than built-in model
selections. No checkpoint weights are redistributed. Official source links
and family import limits are documented in `docs/DaSiWa-models.md`.
Imported CivitAI H3 files retain
creator/source provenance and verification receipts. Underlying model licenses
and creator distribution terms continue to apply; Maestro's application license
does not grant rights in these weights. See `docs/H3-checkpoint-import.md`.

## MATLOWAI MiniMax H3 fused four-step checkpoint

The optional experimental model definitions
`minimax_h3_fused_turbo` and `minimax_h3_ref2va_fused_turbo` download the
same revision-pinned community checkpoint from
**MATLOWAI/minimax-h3-fused-turbo-int8-convrot**. It combines MiniMax H3,
the xmarre Ref2VA delta approximation, LightX2V Turbo, Mystic, and ConvRot
conversion components. No model weights are redistributed in this source
repository.

- Model revision: `3b51096a1bf67608d98131116558202208fcf195`
- Expected checkpoint SHA-256:
  `4262e4e9963c553fa00016bbe83961407a4fc0a888be95fd836c8d4f2304e48b`
- Source: https://huggingface.co/MATLOWAI/minimax-h3-fused-turbo-int8-convrot
- License: https://huggingface.co/MATLOWAI/minimax-h3-fused-turbo-int8-convrot/blob/main/LICENSE
- Required notices: https://huggingface.co/MATLOWAI/minimax-h3-fused-turbo-int8-convrot/blob/main/NOTICE

The matching experimental INT8 ConvRot video VAE is downloaded separately
from **Kijai/MiniMax-H3-experimental**. It is pinned to revision
`a3e7d8da4ae7ba8df0779094cf5ab9d6ee855fe4`, with expected SHA-256
`9bb2d96f218c76babd85e0611b85ca8fb330a90546c01a0005e8a58a59593410`.
Source: https://huggingface.co/Kijai/MiniMax-H3-experimental/blob/a3e7d8da4ae7ba8df0779094cf5ab9d6ee855fe4/minimax_h3_video_vae_int8_convrot.safetensors

Users must review the linked model license and NOTICE before downloading or
using this optional checkpoint; its terms and geographic scope differ from
Maestro's application license.

## Wan2GP v17.17 H3 performance patterns

The bounded H3 plain-text embedding cache and two-tile VAE decode path adapt
performance patterns from **deepbeepmeep/Wan2GP** v17.17, commit
`6479db36bdc2619a904a852bba9c2d78e1a83f82` (8 October 2026). Maestro retains
its model loader, reference conditioning, tiled blending and memory guards.
The upstream WanGP Community License 2.0 is preserved in
`app/LICENSES/WanGP-Community-2.0.txt`; older Diffusers-derived VAE components
retain their Apache-2.0 notices.

Source: https://github.com/deepbeepmeep/Wan2GP/tree/6479db36bdc2619a904a852bba9c2d78e1a83f82/models/minimax_h3

## Black Forest Labs FLUX 3 Image Klein

The optional native FLUX 3 integration adapts Black Forest Labs' reference
DiT, autoencoder, sampling and reference-preparation code from revision
`45e57c9fb06f9751cdced29a65c5d2171003be05`. Its Apache-2.0 license is preserved
in `app/models/flux3/LICENSE`, with adaptation details in
`app/models/flux3/THIRD_PARTY_NOTICES.md`. Qwen3-VL model code is provided by
the existing Transformers dependency.

Source: https://github.com/black-forest-labs/flux-3-image-klein/tree/45e57c9fb06f9751cdced29a65c5d2171003be05

Model weights download on demand from separately licensed public WanGP mirrors
and are not redistributed in Maestro's source. The BFL model license and notice
are preserved in `app/models/flux3/WEIGHTS_LICENSE.md` and `WEIGHTS_NOTICE.md`.
The pinned weight revision and download verification are documented in
`docs/Flux-3-Klein.md`. The optional BFL prompt-upsampler weights are not
installed by this integration.

## WanGP v18.10 options

H3 LightVAE loading, the dated TaoMate FL2VA profile, optional WGPKernels
dispatch, ConvRot embeddings and Fish Drama 3 integration adapt WanGP revision
`de302eec64b692dc83949d687cadf7d60bd74091`. WanGP contributions retain its
Community License 2.0 at `app/LICENSES/WanGP-Community-2.0.txt`. Fish Audio
and codec source retain their separate license texts in
`app/models/TTS/fish_audio/LICENSE_FISH_AUDIO` and `LICENSE_DAC`.
The Fish port includes WanGP's small native CPU expert libraries and source,
with their license and hashes in `app/models/TTS/fish_audio/native_cpu/`.
Portable PyTorch expert math remains a fallback. The optional vLLM path is
capability-gated and graph-free; it does not include upstream CUDA Graphs or
partial expert GPU residency.
WGPKernels is an optional separately downloaded package; its upstream package
license applies. Model weights retain their respective model licenses.

Source: https://github.com/deepbeepmeep/WanGP/tree/de302eec64b692dc83949d687cadf7d60bd74091

## WanGP October 2026 feature ports

The portable quantized reference-cache layout and FlashVSR+ runtime changes
adapt WanGP revision `9905f0df941e5ec7b0c80e32555d3a61fe415726`.
WanGP additions retain its Community License 2.0, preserved at
`app/LICENSES/WanGP-Community-2.0.txt`. Existing Diffusers and FlashVSR
Apache-2.0 notices remain in place. Component provenance is in
`app/shared/reference_cache.NOTICE` and `docs/FlashVSR.md`.

Source: https://github.com/deepbeepmeep/WanGP/tree/9905f0df941e5ec7b0c80e32555d3a61fe415726

The optional kernel wheels and H3/FlashVSR+ model assets download separately;
this source change redistributes none of those weights or wheels. See
`docs/optional-kernel-pins.md` and `docs/H3-LightX2V-Accelerators.md` for pins.

## Models added in Maestro v4.3.0

WanGP contributions to the new model runtimes retain the
[WanGP Community License 2.0](app/models/LICENSE.WanGP.txt). Comfy-Org's
Ideogram FP8 package and the upstream architecture and weights have separate
terms. [Ideogram 4 notices](app/models/ideogram4/THIRD_PARTY_NOTICES.md)

The Ming port retains the [upstream MIT license](app/models/ming_image/LICENSE.upstream).
Separate component notices and model terms are included for
[ABot-World Iris](app/models/abot_world/THIRD_PARTY_NOTICES.md),
[MAGI-2](app/models/magi2/NOTICE.md) and
[LingBot-Map 2](app/models/lingbot_map2/LICENSE.txt).

## Qwen4 local text writers and web media import

The experimental Qwen4 WanGP worker downloads the pinned WanGP runtime under
its upstream license. Shared model files and the license download from the
pinned DeepBeepMeep repository. The llama.cpp option downloads Kitani's
separate GGUF from its model repository.
[WanGP runtime source](https://github.com/deepbeepmeep/WanGP/tree/9dd430f6196ea11a05938323273555d2e48d5d2a) ·
[WanGP Qwen4 model and license](https://huggingface.co/DeepBeepMeep/Qwen4/tree/ace8c0a63ee529a18ff9043477a0d64ce00ad971) ·
[Kitani Qwen4 GGUF](https://huggingface.co/kitaniai/Qwen4-35B-A3B-Uncensored-GGUF/tree/4701ec8c1c1ed131546f1d7614e46fdf4d8f3a76)

Web media import fetches the pinned standalone yt-dlp tool from its official
release. Maestro checks the SHA-256 before first use.
[yt-dlp source and license](https://github.com/yt-dlp/yt-dlp/blob/2026.11.23/LICENSE) ·
[yt-dlp release](https://github.com/yt-dlp/yt-dlp/releases/tag/2026.11.23)

## Ideogram 4.6 Dev FP8 and INT8

The [Ideogram 4.6 runtime provenance](app/models/ideogram46/UPSTREAM_SOURCE.md)
records the pinned upstream source and Maestro adaptations. The vendored code
retains its [Apache 2.0 license](app/models/ideogram46/vendor/LICENSE.md).
The separate [official FP8 weights](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8)
require publisher approval and follow the
[Ideogram 4.6 Non-Commercial Model Agreement](https://ideogram.ai/legal/non-commercial-model-agreement/).
Maestro downloads those weights when an approved account first uses or installs the model.
The optional [INT8 ConvRot transformer](https://huggingface.co/DeepBeepMeep/Ideogram4/tree/b3fc2722c42724ea6924a46e0d7d8e55762d42f5)
uses the same official text encoder and VAE.

## H3 reference compression

See the [WanGP codec helper notices](app/shared/codec_pruning/NOTICE.md)
and [H3 adapter provenance](app/models/minimax_h3/UPSTREAM.md#codecopsd-visual-reference-pruning)
for the source revisions and separate weights used by CodecOPSD.

## ACE Music V1 Flash

Maestro downloads the [ACE Music runtime](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/tag/v0.1.0),
[uv](https://github.com/astral-sh/uv/releases/tag/0.13.12) and
[model snapshot](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/tree/6b621b4961ba8f2a276079ca3b179924eb6ac5ca)
on demand. The workstation owner can review the
[ACE Music Community License and Acceptable Use Policy](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/6b621b4961ba8f2a276079ca3b179924eb6ac5ca/LICENSE)
before enabling the model.

## Native Krea 2 Identity Edit

This branch modifies Maestro's WanGP-based model selection, adapter ownership, and
reference placement, including E4M3 compatibility checks. The feature commits
are dated December 17-20, 2026.
Maestro and WanGP license texts and existing component notices continue to apply.

Identity Edit V2 adapters are community derivatives released by Lars Bouaraba.
The contribution references the adapters by filename. Obtain the weights and
their accompanying notices from the [pinned upstream release](https://huggingface.co/conradlocke/krea2-identity-edit/tree/f33b26291c640e8ec50b0da420bfee3c9a660daa).
The [Krea 2 Identity Edit guide](docs/Krea-2-Identity-Edit.md) records placement
provenance and model license information.
