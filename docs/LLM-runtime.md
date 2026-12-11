# Local LLM CUDA runtime

Most Maestro local writers use a separate **llama-server** process. The WanGP
Qwen4 options use a separate Python worker with WanGP's inference engine.

When **Settings → LLM → CUDA** is selected, device detection allows up to
120 seconds for llama-server startup. A timeout means CUDA availability could
not be verified. Maestro reports that timeout with the startup output it
captured, including any driver or library messages. Only a completed check
with actual CUDA device rows permits GPU loading; a partial device list from
a timed-out process is not accepted. Maestro keeps the selected device and
does not switch to CPU automatically.

## Qwen4 35B A3B Uncensored

Choose **Qwen4 35B A3B Uncensored (Text, Experimental)** in
**Settings → Integrations → LLM Model** with **Local** and **CUDA**.
Studio can use the same writer or select it under **Studio Prompt Enhancer**
when Experimental settings are enabled.

Maestro downloads [Kitani’s Q4_K_M GGUF](https://huggingface.co/kitaniai/Qwen4-35B-A3B-Uncensored-GGUF/tree/4701ec8c1c1ed131546f1d7614e46fdf4d8f3a76)
on first use. The 36 GB file contains a 13.11 GiB n-gram table that llama.cpp
keeps in system RAM. The release provides text generation. Use a
vision-capable writer for jobs that need the LLM to inspect images.

The 24 GB CUDA profile uses a 32,768-token context, one server slot,
Flash Attention, Q8 key and value caches, and automatic GPU placement.
The fit targets 1.5 GiB of free VRAM. Allow at least 32 GB of system RAM and
40 GB of free disk space for the model and runtime. A separate runtime
cache uses [llama.cpp b12973](https://github.com/ggml-org/llama.cpp/releases/tag/b12973)
or a compatible newer build.

Short and schema-constrained requests use direct answers. General creative
enhancement can use Qwen4’s low reasoning tier with up to 1,024 reasoning
tokens. Individual workflows can request a different budget. Sampling uses
a top-k of 20 with temperature 0.7 and top-p 0.80 for direct answers, or
temperature 1.0 and top-p 0.95 with thinking enabled.

## Qwen4 35B A3B with WanGP

In **Settings → Integrations → LLM Model**, choose **WanGP Auto** or
**WanGP Low VRAM** with the Local provider. You can use either selection for
Director or under **Studio Prompt Enhancer**. The first load downloads the
selected weights, shared components, and CUDA kernels into Maestro's LLM cache.
Both profiles are experimental text writers.

- **Auto** chooses IQ4_XS for most GPUs, IQ2_XS on systems below 24 GB VRAM
  with less than 32 GB of system RAM, or NVFP4 on supported RTX 50-series
  cards with at least 24 GB VRAM. It uses DFlash2 on compatible systems with
  at least 16 GB VRAM and WanGP LM decoding kernels. The existing MTP setting selects native MTP instead
  of DFlash2 on that hardware tier.
- **Low VRAM** uses IQ2_XS and runs without a draft model. Use this when
  memory is tight or you want to prioritize speed over weight precision.
- On 8–12 GB GPUs, the worker enables WanGP's faster CPU expert path.
  It places frequently used experts on the GPU, uses system RAM for the
  rest, and reads the n-gram table from a memory-mapped file. The context
  limit is 65,536 tokens. WanGP selects a Q4 KV cache on compatible GPUs
  and uses its INT8 or BF16 fallback elsewhere. The standard GGUF path
  runs the recurrent layers without CUDA graph capture.

These profiles target NVIDIA RTX 30-series or newer GPUs with at least 8 GB
VRAM on Windows or Linux. The kernel wheels require Python 3.11 with Torch
2.10.0 and CUDA 13, or Python 3.10 with Torch 2.7.1 and CUDA 12.8. Allow about
24–32 GiB of disk space for one model profile and its runtime. Additional
profiles share the tokenizer, n-gram table, and other common files. Plan
for at least 32 GB of system RAM when using the heavier quantizations.

Maestro owns startup and shutdown of the worker and preserves the independent
llama.cpp Qwen4 option. The WanGP worker uses the checkpoint's own chat
format with the publisher's refusal edit. Structured requests provide their
schema to the writer and use Maestro's existing output validation.

## Underdog Saluki 27B

Choose **Underdog Saluki 27B IQ2-Mix Uncensored (Vision, Thinking)** in
**Settings → Integrations → LLM Model** with the Local provider to use
[Kujira's GGUF](https://huggingface.co/Kujira/Underdog-Saluki-27B-1.0-MTP-Abliterated-GGUF).
It is a compressed Qwen3.8-27B derivative of
[Underdog Saluki](https://huggingface.co/ConwayResearch/Underdog-Saluki-27B-1.0).
The selected file is `Underdog-Saluki-27B-1.0-IQ2-mix-MTP-abliterated.gguf`
(approximately 8.35 GB). Maestro also uses the original project's
`mmproj-Underdog-Saluki-27B-1.0-Q8_0.gguf` vision projector (0.63 GB).
Files download when the model is first loaded.

The profile uses a 32,768-token context, one server slot, Flash Attention and
Q8 K/V caches. Its **12 GB VRAM** picker hint estimates weights, projector and
KV cache; it is not a measured fit guarantee for every prompt or image set.
Runtime buffers, recurrent state and other applications also use memory.

Creative writing and prompt enhancement use the existing bounded Qwen thinking
controls and the publisher's thinking sampling settings. Explicit non-thinking
and grammar-constrained requests keep thinking off. The current default writer
is unchanged.

The file includes an MTP prediction head. Ordinary decoding is the default;
enable **MTP acceleration — Experimental** below the local LLM options to try
native speculative decoding. The toggle applies to MTP-capable writers,
including this Saluki file and WanGP Qwen4 Auto on supported GPUs. It also applies to a separate local
enhancement writer when that writer supports MTP.

The preference takes effect on the next writer load; saving it does not unload
or interrupt current work. **Loaded writer: MTP on/off** reports the actual
loaded mode. MTP drafts up to two tokens and may improve decoding speed, but
can use more memory or affect stability. A bounded runtime capability check
requires native MTP support before loading; an incompatible runtime produces
an update-or-disable error. Turn the option off to return to ordinary decoding.
The embedded model/template metadata and existing compatible llama.cpp loader
were checked; end-to-end quality and memory use still require a generation test.

## Windows startup checks

Windows uses the prebuilt llama.cpp CUDA executable and its bundled CUDA DLLs.
If device detection times out, retry the enhanced generation or Director request.
If it repeats, open
Maestro's Pinokio terminal and run these commands from the launcher folder:

```powershell
nvidia-smi
.\app\ckpts\llm\bin\llama-server.exe --list-devices
```

The second command should finish and list a device such as `CUDA0`. Include
both commands' output when reporting a persistent startup failure. A timeout
in this check happens before the writer model is loaded or H3 generation
starts; turning **Enhance prompt** off lets a Studio render proceed without
the writer. **CPU** remains available when explicitly selected in Settings.

## Dialogue enhancement checks

Once the console reports `Model loaded` and completed LLM responses, a dialogue
enhancement error concerns the draft returned by the writer. Maestro checks that
it has usable speaker/text pairs, honors any explicit turn count, and fits the
selected clip's spoken-word budget before asking for the H3 visual prompt.

Rejected attempts print `[Enhance dialogue]` with the specific reason. When a
valid AI-written exchange exceeds the clip's word budget, the next request
copyedits only its spoken text. Each line retains its original speaker and place
in the exchange; the writer receives a target and a hard maximum for each line.
If the edited exchange is still over budget, Maestro provides its measured
word counts and asks for shorter complete utterances for the overlong lines.
Up to two focused requests may follow the copyedit. This dialogue stage uses
at most four writer requests, including the initial draft.
The first copyedit uses structured text output with thinking disabled. Focused
repairs enable low-effort reasoning with 2,048 extra tokens reserved alongside
the 768-token answer allowance, so the writer can reconcile the measured word
counts with complete, meaningful lines. The total response allowance is bounded;
models that do not enforce a separate thinking limit may share it with reasoning.
Maestro checks the edited text against the same duration budget before continuing.
Exact user-supplied lines are never shortened by this stage.

If writing and repair fail, the saved job error includes the last rejection and
clip duration.
For an overlong AI-written exchange, increase the duration or request a more
concise exchange. A 124-frame H3 clip at 24 fps lasts about 5.17 seconds and permits
at most 15 spoken words across all speakers. A 243-frame clip lasts 10.125 seconds
and permits at most 30. A longer conversation needs more time. Malformed
speaker/text pairs or an incorrect turn count require a new draft
rather than a CUDA or memory-setting change.

## Linux CUDA build

The upstream
[Ubuntu llama.cpp archive](https://github.com/ggml-org/llama.cpp/releases/tag/b10964)
is CPU-only.

When **Settings → LLM → CUDA** is selected, Maestro checks `llama-server
--list-devices` before downloading/loading the model. An existing CPU-only Linux
runtime is replaced by a CUDA build of the compatible llama.cpp release. This is
a one-time build, cached under `app/ckpts/llm/bin`; it may take several minutes.
Progress and compiler errors are recorded in `llama-cuda-build.log` in that folder.
Maestro verifies a CUDA device before installing the new runtime and again after
relocation. A successful cached build is reused on later loads.

The build needs Git, CMake 3.24 or newer, Ninja or Make, a C++ compiler compatible
with the installed NVIDIA CUDA toolkit, and the toolkit's `nvcc` compiler. For
RTX 50-series cards use CUDA 12.8 or newer. Maestro searches `CUDACXX`,
`CUDA_HOME`/`CUDA_PATH`, PATH, and `/usr/local/cuda/bin/nvcc`. It does not install
system packages or change the generation environment. Follow the
[upstream CUDA build instructions](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md#cuda)
if these prerequisites are missing, then retry the LLM request.

To use your own compatible CUDA build, set `MAESTRO_LLAMA_BIN` to its directory
before starting Maestro. Include its shared libraries beside the executable;
`llama-server --list-devices` must list a device such as `CUDA0`.

If a known CUDA build no longer sees a GPU, Maestro reports its driver/library
diagnostic instead of rebuilding repeatedly or silently using the CPU. Selecting
**CPU** explicitly remains supported. Startup and model-offload diagnostics are
saved in `logs/llm/llama-server.log`, including failed loads.

The Windows prebuilt CUDA download path is retained. Remote/API writers do not
use this local runtime.
