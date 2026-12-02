# MAGI-2 Preview backend notices

The model handler, defaults, process adapter and worker protocol in this folder are Maestro integration code. The worker obtains inference code only when the optional runtime is first used.

The isolated worker fetches `deepbeepmeep/WanGP` at commit `4f8d5edd93eca2d4f0474d9c21fa913c8ced3fa4` (the pinned source tree identifies this release as WanGP v20.30). The archive is checked against SHA-256 `bf7dc641d1e0c9e6ddf06316beeb8e18360e330599db86e6faab63084de96eb6` before extraction. WanGP's own code is governed by the included [WanGP Community License 2.0](LICENSES/WanGP-Community-License-2.0.txt); its `models/magi2` upstream material carries Apache-2.0, included as [MAGI-2 Apache License](LICENSES/MAGI-2-Apache-2.0.txt).

The pinned NVFP4 Preview and INT8 ConvRot Qwen3.5 files are downloaded from `DeepBeepMeep/Magi_2` revision `32cc21d197100a7f19eecc160c7cbd2898fbcd1c`. Hugging Face exposes no license field for that repository and it has no README or LICENSE file at the pin. The stated model license therefore points to the upstream [SandAI MAGI-2 Preview license](https://huggingface.co/sand-ai/MAGI-2-preview/blob/main/LICENSE) and [Qwen3.5-27B license](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/LICENSE); the quantized repackage does not make its own separate license declaration.

Required VAE files are pinned independently: `DeepBeepMeep/MagiHuman` revision `56bb2218605603870da8fb698fe9ffb4b55158e4` supplies the Stable Audio Open VAE, which is based on [Stability AI's Stable Audio Open 1.0](https://huggingface.co/stabilityai/stable-audio-open-1.0) and is covered by the Stability AI Community License; `DeepBeepMeep/Wan2.2` revision `c3308829fe5145559c1dbd48e5ef1f23c367d4bc` supplies the converted Wan 2.2 VAE, whose upstream [Wan2.2 model](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) is Apache-2.0. The DeepBeepMeep asset repositories do not publish a separate license field for these converted files.

No model weights are bundled with Maestro. The asset URLs, revisions, byte counts and checksums are listed in the handler and [model defaults](../../defaults/magi2.json).
