# ABot-World Iris port

The model adapter, pipeline, transformer, history, action conditions and decoder state are ported from [DeepBeepMeep/WanGP](https://github.com/DeepBeepMeep/WanGP) revision `4f8d5edd93eca2d4f0474d9c21fa913c8ced3fa4`. The upstream WanGP Community License 2.0 applies to its code; the ABot-World Apache-2.0 license, notice and third-party notices are preserved beside it.

The official public BF16 checkpoint is `acvlab/ABot-World-0-5-5B-Iris` at revision `d2a58150d2362d36bbbe30093a6120e688707280`, licensed Apache-2.0. Its official URL, byte size and SHA-256 are pinned in the model default. Model files are downloaded by the user and are not included in this repository. The Wan 2.2 VAE dependency is from that same pinned official repo.

The optional LingBot-Map 2.0 Base Streaming model is publicly available from `robbyant/lingbot-map-v2-base-streaming` at revision `49d6f80be737cdedfb59240b2739fdd71d1cda0a0`; its checkpoint is CC BY-NC 4.0. See `../lingbot_map2/LICENSE.txt` and `../lingbot_map2/LICENSES/THIRD_PARTY.md` for its terms and additional notices.

Maestro changes and CPU-only archive validation are authored in this repository.
