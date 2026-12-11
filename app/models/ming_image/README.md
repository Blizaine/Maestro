# Ming Image 0.2 Design

Maestro supports text-to-image and single-reference image editing with Ming
Image 0.2 Design. You can supply a plain-language prompt or a structured layout.
Optional RGBA PNG output preserves any alpha the model produces.

## Provenance

Code under `upstream/` adapts inclusionAI's Ming-Image implementation at
`578e21e081a7cd385b6c79e36df7e419155681b1`. The active checkpoint uses the
Ming Image 0.2 Design weights at `3538f4c311cf8f5256d631ddb7f47793f741aa2e`
via the prepared DeepBeepMeep/MingImage distribution. The adapter uses MMGP
for model loading and the shared tiled Qwen Image VAE for image processing.

[Upstream MIT license](LICENSE.upstream) · [WanGP Community License 2.0](../LICENSE.WanGP.txt)
