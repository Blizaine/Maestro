# Ideogram 4 attribution

The transformer architecture, latent normalization, and inference schedule derive from the [Apache 2.0 Ideogram OSS implementation](https://github.com/ideogram-oss/ideogram4/tree/990fe1c4e950bb9e9dc90e01c0ad98ba434f83c2). See [Apache 2.0](LICENSE.apache-2.0.txt) for the license text.

The memory-managed pipeline and its PyTorch implementation were adapted from [WanGP at de302ee](https://github.com/deepbeepmeep/WanGP/tree/de302eec64b692dc83949d687cadf7d60bd74091/models/ideogram4). DeepBeepMeep's contributions are covered by the [WanGP Community License 2.0](../LICENSE.WanGP.txt). Maestro adapted model registration, verified downloads, prompt validation, and runtime defaults.

Ideogram 4 is provided under and subject to the [Ideogram Non-Commercial Model Agreement](LICENSE-IDEOGRAM-4-NON-COMMERCIAL.txt). All rights reserved. Copyright © Ideogram, Inc.

The model uses the [Comfy-Org scaled FP8 repack](https://huggingface.co/Comfy-Org/Ideogram-4/tree/2aa6c75ce6d5fabded0ca4d0f76abbfaf8edc87d) of [Ideogram's 4.0 release](https://huggingface.co/ideogram-ai/ideogram-4-fp8). The shared Qwen3-VL encoder is based on [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).
