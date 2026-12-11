# LingBot-Map 2.0 Base Streaming port

The model adapter, streaming history, transformer and reconstruction pipeline are ported from [DeepBeepMeep/WanGP](https://github.com/DeepBeepMeep/WanGP) revision `4f8d5edd93eca2d4f0474d9c21fa913c8ced3fa4`. WanGP code is under the WanGP Community License 2.0 in `LICENSE.txt`. The official LingBot-Map 2.0 Base Streaming model license and third-party notices are retained in `LICENSES/`.

The official checkpoint source is `robbyant/lingbot-map-v2-base-streaming` at revision `49d6f80be737cdedfb59240b2739fdd71d1cda0a0`, with SHA-256 `d3ae62a09d3caaeb0947c4372f6fb23a4c0e85304867fa9702948ba030310e27`. The model weights are licensed CC BY-NC 4.0; the DINOv3 and FAIR noncommercial research terms may also apply. The checkpoint is downloaded by the user and converted using `torch.load(weights_only=True)` to a local BF16 safetensors cache. No checkpoint or example assets are included in this repository.

The reconstruction math, tokenizer-free inputs, camera JSON and PLY output preserve the pinned pipeline. Maestro uses a model-scoped PyTorch SDPA adapter for cached attention and the first source view as the static preview image; it does not add a separate model service or download third-party assets.
