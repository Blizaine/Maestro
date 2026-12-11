"""Isolated process used by Maestro's Kandinsky SR tools."""

import argparse
import json
import math
import time
from pathlib import Path

from spec import BUNDLES


def _event(**event):
    print("MAESTRO_KANDINSKY " + json.dumps(event), flush=True)


def _progress(phase, step=0, total=0):
    _event(phase=phase, step=step, total=total)


def _check_runtime():
    import torch
    from diffusers import Kandinsky6SRPipeline
    from kandinsky_image_sr import KandinskyImageSRPipeline

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("Kandinsky SR requires NVIDIA CUDA with native bfloat16 support.")
    return torch, KandinskyImageSRPipeline, Kandinsky6SRPipeline


def _fetch_bundle(kind, folder):
    from huggingface_hub import snapshot_download

    bundle = BUNDLES[kind]
    if not bundle.is_present(folder):
        _progress("Downloading Kandinsky ImageSR 2.0" if kind == "image"
                  else "Downloading Kandinsky Video SR 2.0")
        snapshot_download(
            repo_id=bundle.repo_id, revision=bundle.revision, local_dir=folder,
            allow_patterns=list(bundle.files), max_workers=3,
        )
    if not bundle.is_present(folder):
        raise RuntimeError(f"The {bundle.name} model download is incomplete.")


def _resize_image(args, pipe):
    from PIL import Image, ImageOps

    _progress("Upscaling image")
    with Image.open(args.input) as source:
        source = ImageOps.exif_transpose(source)
        alpha = None
        if "A" in source.getbands() or "transparency" in source.info:
            alpha = source.convert("RGBA").getchannel("A")
        icc = source.info.get("icc_profile") if source.mode in {"RGB", "RGBA"} else None
        result = pipe(
            source.convert("RGB"), upscale_factor=int(args.scale), creativity=args.creativity,
            tile_batch_size=1,
        ).images[0]
        if alpha is not None:
            result.putalpha(alpha.resize(result.size, Image.Resampling.LANCZOS))
        result.save(args.output, icc_profile=icc)
    _progress("Upscaling image", 1, 1)


def _padded_frames(frames, pipe, scale):
    import numpy as np
    from PIL import Image

    width, height = frames[0].size
    # A multiple of eight VAE strides also stays aligned after the 9/8
    # pre-resize used by the official 2.25x inference path.
    alignment = pipe.vae_scale_factor_spatial * (8 if scale == 2.25 else 1)
    tile_h, tile_w = max(t[0] for t in pipe.transformer_tile_sizes), max(t[1] for t in pipe.transformer_tile_sizes)
    padded_width = math.ceil(max(width, tile_w / scale) / alignment) * alignment
    padded_height = math.ceil(max(height, tile_h / scale) / alignment) * alignment
    if padded_width == width and padded_height == height:
        return frames
    padding = ((0, padded_height - height), (0, padded_width - width), (0, 0))
    return [Image.fromarray(np.pad(np.asarray(frame), padding, mode="edge")) for frame in frames]


def _configure_video_attention(transformer, *, sparse):
    import torch
    from diffusers.models.transformers.transformer_kandinsky6_sr import (
        Kandinsky6SRAttention,
        apply_rotary,
        nabla_block_mask,
    )

    sparse_attention = None
    if sparse:
        from torch.nn.attention.flex_attention import flex_attention

        # Compile the attention kernel without compiling every transformer
        # block and its feed-forward layers for each input geometry.
        torch._inductor.config.max_autotune = True
        sparse_attention = torch.compile(flex_attention, fullgraph=True)

    class VideoAttention:
        def __init__(self):
            self.attention = sparse_attention

        def __call__(self, layer, hidden_states, rotary_emb, sparse_params):
            heads = (layer.num_heads, -1)
            q = layer.to_query(hidden_states).unflatten(-1, heads)
            k = layer.to_key(hidden_states).unflatten(-1, heads)
            v = layer.to_value(hidden_states).unflatten(-1, heads).transpose(1, 2)
            q = apply_rotary(layer.query_norm(q.float()).to(q.dtype), rotary_emb).transpose(1, 2)
            k = apply_rotary(layer.key_norm(k.float()).to(k.dtype), rotary_emb).transpose(1, 2)
            if self.attention is not None:
                mask = nabla_block_mask(q, k, sparse_params["sta_mask"], thr=sparse_params["threshold"])
                try:
                    output = self.attention(q, k, v, block_mask=mask)
                except (torch._dynamo.exc.BackendCompilerFailed, torch._dynamo.exc.Unsupported):
                    _progress("Using standard video attention")
                    self.attention = None
            if self.attention is None:
                output = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            return layer.out_layer(output.transpose(1, 2).flatten(2, 3))

    processor = VideoAttention()
    for layer in transformer.modules():
        if isinstance(layer, Kandinsky6SRAttention):
            layer.set_processor(processor)


def _resize_video(args, pipe, generator, available_gib):
    from video import upscale_video

    def infer(frames):
        width, height = frames[0].size
        result = pipe(
            video=_padded_frames(frames, pipe, args.scale), resolution_scale=args.scale,
            num_inference_steps=2, tiles_batch_size=1, generator=generator,
        ).frames[0]
        target = (math.floor(width * args.scale + 0.5), math.floor(height * args.scale + 0.5))
        if any(frame.width < target[0] or frame.height < target[1] for frame in result):
            raise RuntimeError("Kandinsky returned a video frame smaller than the requested resolution.")
        return [frame.crop((0, 0, *target)) for frame in result]

    # Reserve headroom for the VAE and the high-resolution blend canvas.
    max_frames = 17 if available_gib >= 16 else 13 if available_gib >= 10 else 9
    upscale_video(
        args.input, args.output, scale=args.scale, infer=infer, progress=_progress,
        ffmpeg=args.ffmpeg, ffprobe=args.ffprobe, max_frames=max_frames,
        max_window_pixels=2_400_000 if available_gib >= 16 else 1_600_000,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--kind", choices=BUNDLES)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scale", type=float)
    parser.add_argument("--creativity", type=int, default=4)
    parser.add_argument("--ffmpeg")
    parser.add_argument("--ffprobe")
    args = parser.parse_args()

    torch, image_pipeline, video_pipeline = _check_runtime()
    if args.check:
        return

    started = time.perf_counter()
    available_gib = torch.cuda.mem_get_info()[0] / (1024 ** 3)
    torch.cuda.reset_peak_memory_stats()
    _fetch_bundle(args.kind, args.model_dir)
    _progress("Loading Kandinsky model")
    pipe_type = image_pipeline if args.kind == "image" else video_pipeline
    pipe = pipe_type.from_pretrained(args.model_dir, dtype=torch.bfloat16, local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    if args.kind == "video":
        # The pinned Diffusers bank contains both scale-specific models. Keep
        # only the model this job uses before installing offload hooks.
        bank = pipe.latent_upscaler
        scale = 2 if args.scale == 2.25 else int(args.scale)
        selected = bank._models[bank.config.scales.index(scale)]
        if scale == 2:
            # In this pinned release the x2 forward only calls
            # mid_input_proj and x2_branch. The other weights were loaded
            # for checkpoint compatibility and are never used for x2.
            for name in ("input_proj", "pre_blocks", "upsample_1", "mid_blocks", "mid_output_head",
                         "upsample_2", "post_blocks", "output_proj"):
                delattr(selected, name)
        bank._models = torch.nn.ModuleList([selected])
        bank.register_to_config(scales=(scale,))
    if args.kind == "image" and available_gib >= 18:
        pipe.to("cuda")
    elif available_gib < 13:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.enable_model_cpu_offload()
    if args.kind == "image":
        torch.manual_seed(42)
        _resize_image(args, pipe)
    else:
        _configure_video_attention(pipe.transformer, sparse=available_gib >= 13)
        generator = torch.Generator("cuda").manual_seed(42)
        with torch.inference_mode():
            _resize_video(args, pipe, generator, available_gib)
    print(json.dumps({
        "seconds": round(time.perf_counter() - started, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2)),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2)),
    }), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        _event(error=str(error))
        raise
