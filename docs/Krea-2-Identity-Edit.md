# Krea 2 Identity Edit in Maestro

In **Studio > Image > Generate**, select a supported built-in or imported Krea 2 checkpoint. The **Krea generation mode** menu offers Text-to-image, Identity Edit v1.2, Identity Edit V2 R128, and Identity Edit V2 Full. Maestro checks the local checkpoint, adapter, and vision encoder and explains why a mode is unavailable. Structural compatibility means the files fit the route. Generation verification requires a successful native run.

## Install adapters

Keep one copy of each adapter you want to use in the configured Krea 2 LoRA directory. The default is `app/loras/krea2/` relative to the repository root. An installation with a custom LoRA root or `--lora-dir-krea2` uses its configured directory.

| Mode | Adapter file | Source |
| --- | --- | --- |
| Identity Edit v1.2 | `krea2_identity_edit_v1_2.safetensors` | [Maestro's existing v1.2 source](https://huggingface.co/DeepBeepMeep/krea-2/tree/main) |
| Identity Edit V2 R128 | `krea2_identity_edit_v2_r128.safetensors` | [Lars Bouaraba's Identity Edit release](https://huggingface.co/conradlocke/krea2-identity-edit/tree/f33b26291c640e8ec50b0da420bfee3c9a660daa) |
| Identity Edit V2 Full | `krea2_identity_edit_v2.safetensors` | [Lars Bouaraba's Identity Edit release](https://huggingface.co/conradlocke/krea2-identity-edit/tree/f33b26291c640e8ec50b0da420bfee3c9a660daa) |

Follow the model repository's license and notice for each release. Keep `LICENSE.pdf`, `LICENSE_V2.md`, and `NOTICE` with the V2 Full weights. Maestro manages the selected Identity Edit adapter automatically. Leave it out of the user LoRA stack. Compatible user LoRAs can still be selected separately.

## References, switching and presets

- A single reference uses **Subject** settings. With two references, **Image 1 is Scene** and **Image 2 is Subject**.
- In native V2 modes, **Aligned** centers the reference grid on the canvas. **Beside** places the reference beside the canvas in the positional encoding. **Bag of features** is experimental and collapses the reference's spatial positions to the canvas center. Explicit outpainting offsets take precedence. Likeness and grounding are independent controls.
- Switching checkpoints in Generate keeps the exact active native edit version when the destination supports it. If that version is unavailable, Maestro keeps the current checkpoint and shows the reason. Explicitly choosing **Text-to-image** keeps attached references visible and asks you to remove them or return to Identity Edit before generating.
- Settings are remembered per checkpoint and adapter. Presets restore the selection and saved settings, including placement, likeness, grounding and selected LoRAs. Older presets default placement to **Aligned**. Attach reference images again when restoring a preset in a fresh session.

## Checkpoint formats

Native Identity Edit checks dense BF16, FP16 and FP32, the stock Quanto INT8 layout, supported row-scaled INT8 ConvRot, and two E4M3 FP8 layouts: plain FP8 and marked FP8 with a scalar FP32 weight scale. Mixed FP8 and dense projections can coexist. The check uses the transformer's logical tensor names and shapes, including those in an all-in-one checkpoint, and validates each adapter target. Other FP8 layouts and quantization formats need separate support. Existing imports can expose the compatible modes after an update without reimporting or duplicating weights.

## Validation

Four native UI generations completed on an RTX 5080. The Full and R128 runs used one reference, eight steps, a 768 × 1024 canvas, subject likeness 2, grounding 768, and Aligned placement.

| Checkpoint and mode | Active / resident adapters | Generation / total job | Sampled peak VRAM | Minimum available system RAM |
| --- | ---: | ---: | ---: | ---: |
| Stock Turbo INT8, Full | 1 / 1 | 59 s / 63.25 s | 15.47 GB | 0.40 GB |
| Hyphoria INT8 ConvRot, Full restored after restart | 1 / 1 | 64 s / 70.23 s | 15.47 GB | 0.24 GB |
| Hyphoria, R128 | 1 / 1 | 21 s / 27.11 s | 15.17 GB | 0.74 GB |
| Hyphoria, Text-to-image | 0 / 0 | 9 s / 13.88 s | 14.83 GB | 1.62 GB |

Full worked on both tested INT8 checkpoints, with as little as **0.24 GB** of available system RAM. The native V2 R128 route also completed on both E4M3 layouts using the same edit settings. Each run used one vision-conditioned reference and exactly one R128 adapter. Returning to text-to-image on the scaled checkpoint completed with zero active or resident adapters. Both edit results passed manual visual review.

| E4M3 checkpoint and mode | Generation / total job | Sampled peak VRAM | Minimum available system RAM |
| --- | ---: | ---: | ---: |
| Plain E4M3 with BF16 layers, R128 | 82 s / 88.70 s | 15.22 GB | **0.06 GB** |
| Scalar-scaled E4M3, R128 | 70 s / 85.31 s | 15.25 GB | 1.25 GB |
| Scalar-scaled E4M3, Text-to-image cleanup | 48 s / 61.55 s | 14.63 GB | 3.52 GB |

The FP8 header checks matched 256 targets for each of v1.2, V2 R128 and V2 Full on both checkpoints. GPU generation on FP8 was tested with **V2 R128**. The UI reports structural compatibility separately from generation verification and marks a pair generation verified after a successful native job in the current runtime session.

System RAM headroom remains a known limitation, especially for the plain FP8 run. VRAM figures are sampled device-wide peaks. Timings describe individual runs.

### Focused tests

Run from the repository root with the project's Python test dependencies installed, including PyTorch, NumPy and Pillow for reference preprocessing. The commands below use a POSIX shell. In PowerShell, set `$env:PYTHONPATH = 'app'` once, then run the Python commands without the inline prefix.

```sh
PYTHONPATH=app python -B -m unittest discover -s tests -p 'test_krea_identity_*.py'
PYTHONPATH=app python -B -m unittest discover -s tests -p 'test_krea2_*.py'
PYTHONPATH=app python -B -m unittest discover -s tests -p 'test_studio_preference_persistence.py'
npm --prefix ui ci
node tests/ui/krea_placement.cjs
```

The mounted checkpoint-selection test also needs the Playwright Node package and Chromium. One option is to install Playwright into the ignored UI dependency directory without changing the lockfile.

```sh
npm --prefix ui install --no-save --package-lock=false playwright
npx --prefix ui playwright install chromium
MAESTRO_PLAYWRIGHT="$PWD/ui/node_modules/playwright" node tests/ui/krea_checkpoint_selection.cjs
```

Alternatively, set `MAESTRO_PLAYWRIGHT` to the absolute path of an existing Playwright package and run `node tests/ui/krea_checkpoint_selection.cjs`. Set `MAESTRO_CHROME` if using an existing Chromium-based browser executable. The mounted test mocks the backend and requires no model weights or GPU.

## Attribution

This contribution modifies Maestro and its WanGP-based integration. See the [license](../LICENSE) and [third-party notices](../THIRD_PARTY_NOTICES.md). The V2 adapter and upstream placement behavior come from [Lars Bouaraba's community release](https://huggingface.co/conradlocke/krea2-identity-edit) and [ComfyUI Krea2 Edit](https://github.com/lbouaraba/comfyui-krea2edit/blob/main/CHANGELOG.md). The adapters retain their upstream model terms.
