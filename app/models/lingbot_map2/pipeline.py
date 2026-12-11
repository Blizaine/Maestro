# WanGP pipeline for Robbyant LingBot-Map 2.0 Base Streaming. See LICENSE.txt and LICENSES/.
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Event
import io
import json
import math
from pathlib import Path
import zipfile

import cv2
import numpy as np
import torch
from accelerate import init_empty_weights
from mmgp import offload
from tqdm import tqdm

from models.recon3d.geometry import cameras_json, opencv_to_gltf
from models.worldmirror.geometry import quat_to_rotmat
from .mesh3d import points_to_splats, splats_to_ply, write_points_ply
from shared.utils import files_locator as fl
from shared.utils.phase_progress import PhaseProgress, check_abort, generation_progress, set_phase_status
from .video import decode_video_frame_indices_ffmpeg, probe_video_stream_metadata
from .video import tensor_video_to_rgb
from .history import PREFIX, WINDOW, StreamHistory
from .runtime import runtime
from .settings import ARCH, CONFIG_FILE, DEFAULTS, normalize_settings
from .transformer import LingBotMap, QKV_SPLIT_MAP


def working_size(width, height):
    """Fit the first view to the trained 512-pixel long edge and the nearest 16-pixel patch grid."""
    if min(width, height) <= 0:
        raise ValueError("The first scene view needs a positive width and height.")
    patches = max(1, round(32 * min(width, height) / max(width, height)))
    short = patches * 16
    return (512, short) if width >= height else (short, 512)


def prepare(rgb, width, height):
    """Released floating-point INTER_AREA cover resize and centre crop, including fractional RGB values."""
    h, w = rgb.shape[:2]
    scale = max(width / w, height / h)
    w, h = round(w * scale), round(h * scale)
    image = cv2.resize(rgb.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    left, top = (w - width) // 2, (h - height) // 2
    return torch.from_numpy(image[top:top + height, left:left + width].copy()).div_(255)


def views(photos, video, max_frames):
    indices = []
    size = photos[0].size if photos else None
    video_frames = None
    if isinstance(video, (str, Path)):
        metadata = probe_video_stream_metadata(video)
        if metadata is None or not metadata["frame_count"]:
            raise ValueError("Could not read the frames of the reference video.")
        total = metadata["frame_count"]
        indices = np.linspace(0, total - 1, min(total, max_frames)).round().astype(int).tolist()
        if size is None:
            size = (metadata["display_width"], metadata["display_height"])
    elif video is not None:
        video_frames = tensor_video_to_rgb(video)
        total = len(video_frames)
        if total:
            indices = np.linspace(0, total - 1, min(total, max_frames)).round().astype(int).tolist()
        if size is None and total:
            size = (video_frames.shape[2], video_frames.shape[1])
    if size is None:
        raise ValueError("LingBot-Map needs eight ordered views. Supply photos or a reference video.")
    width, height = working_size(*size)
    stopped = Event()
    def decode(selected):
        if video_frames is not None:
            return [
                (f"frame {index}", prepare(video_frames[index], width, height))
                for index in selected
                if not stopped.is_set()
            ]
        # A virtual media decoder reads the intervening frames. Bound sparse reads too.
        batches = [[i] for i in selected] if selected[-1] - selected[0] > 32 else [selected]
        out = []
        for batch in batches:
            if stopped.is_set():
                break
            frames = decode_video_frame_indices_ffmpeg(video, batch, bridge="numpy")
            for i, frame in zip(batch, frames, strict=True):
                if stopped.is_set():
                    return out
                out.append((f"frame {i}", prepare(frame, width, height)))
        return out
    def read():
        for i, photo in enumerate(photos):
            check_abort()
            yield f"photo {i + 1}", prepare(np.asarray(photo.convert("RGB")), width, height)
        if not indices:
            return
        if len(indices) <= 8:
            for item in decode(indices):
                check_abort()
                yield item
            return
        with ThreadPoolExecutor(max_workers=1) as decoder:
            def submit(first):
                return decoder.submit(copy_context().run, decode, indices[first:first + 8])
            pending = submit(0)
            try:
                for first in range(0, len(indices), 8):
                    ready = pending.result()
                    if first + 8 < len(indices):
                        pending = submit(first + 8)
                    for item in ready:
                        check_abort()
                        yield item
            finally:
                stopped.set()
                pending.cancel()
    return len(photos) + len(indices), (width, height), read()


def cameras(codes, width, height):
    n = len(codes)
    pose = torch.eye(4, device=codes.device).repeat(n, 1, 1)
    pose[:, :3, :3] = quat_to_rotmat(codes[:, 3:7])
    pose[:, :3, 3] = codes[:, :3]  # this checkpoint directly regresses camera-to-world
    intr = codes.new_zeros(n, 3, 3)
    intr[:, 0, 2], intr[:, 1, 2], intr[:, 2, 2] = width / 2, height / 2, 1
    intr[:, 0, 0] = (width / 2) / (codes[:, 8] / 2).tan()
    intr[:, 1, 1] = (height / 2) / (codes[:, 7] / 2).tan()
    if not bool(torch.isfinite(pose).all() & torch.isfinite(intr).all() & (intr[:, 0, 0] > 0).all() & (intr[:, 1, 1] > 0).all()):
        raise ValueError("LingBot-Map could not estimate valid cameras for this sequence.")
    return pose, intr


def arrival_groups(total, interval):
    """The prefix attends jointly. Subsequent views visit a loaded block in order, each with its own clock and KV update."""
    yield [(0, PREFIX, total > PREFIX)]
    start = PREFIX
    for first in range(PREFIX, total, 8):
        arrivals = []
        for index in range(first, min(first + 8, total)):
            keep = index + 1 < total and (index - PREFIX) % interval == 0
            arrivals.append((start, 1, keep))
            start += int(keep)
        yield arrivals


def sample_view(depth, confidence, rgb, pose, intr, threshold, budget, generator):
    height, width = depth.shape
    valid = torch.where(((confidence >= threshold) & (depth > 0)).flatten())[0]
    available = len(valid)
    if available > budget:
        valid = valid[torch.randperm(available, device=valid.device, generator=generator)[:budget]]
    z = depth.flatten()[valid]
    xy = torch.stack(((valid % width - width / 2) / intr[0, 0], (valid // width - height / 2) / intr[1, 1]), -1)
    points = torch.cat((xy * z[:, None], z[:, None]), -1) @ pose[:3, :3].T + pose[:3, 3]
    # A sample covers its pixel's footprint, widened by the linear sampling interval for a thinned view.
    radius = z * (0.5 * math.sqrt(max(1, available / max(1, budget)))) / (intr[0, 0] * intr[1, 1]).sqrt()
    return torch.cat((opencv_to_gltf(points), rgb.reshape(-1, 3)[valid], radius[:, None]), -1).cpu()


class Pipeline:
    def __init__(self, filename, model_type, save_quantized=False):
        with open(fl.locate_file(f"{ARCH}/{CONFIG_FILE}"), encoding="utf-8") as f:
            config = json.load(f)
        if (config["architecture"], config["training_mode"], config["spatial_rope"], config["scale_frames"], config["sliding_window"], config["camera_iterations"]) != (
                "dinov3_vitl16_causal24", "causal", "max", PREFIX, WINDOW, 4):
            raise ValueError("Expected the LingBot-Map 2.0 Base Streaming configuration.")
        with init_empty_weights(include_buffers=True):
            self.transformer = LingBotMap().to(dtype=torch.bfloat16)
            self.transformer.aggregator.patch_embed.rope_embed.float()
        offload.load_model_data(self.transformer, filename, fused_split_map=QKV_SPLIT_MAP, writable_tensors=False, default_dtype=None)
        self.transformer.eval().requires_grad_(False)
        self.transformer._convertWeightsFloatTo = None
        for module in self.transformer.modules():
            module._lock_dtype = None
        if save_quantized:
            from wgp import save_quantized_model
            save_quantized_model(self.transformer, model_type, filename, torch.bfloat16, None,
                                 convrot_prefixes=("aggregator.patch_embed.blocks.", "aggregator.frame_blocks.", "aggregator.global_blocks.", "camera_head.trunk."))
        self._interrupt = False

    @generation_progress
    @torch.inference_mode()
    def generate(self, input_prompt="", seed=0, custom_settings=None, original_input_ref_images=None,
                 input_ref_images=None, input_frames=None, input_video=None, video_guide=None,
                 callback=None, set_progress_status=None, **kwargs):
        """WGP call contract: consume ordered photos and its predecoded guide frames."""
        del input_prompt, callback, set_progress_status
        settings = normalize_settings(custom_settings)
        set_phase_status("Preparing Scene Views")
        photos = original_input_ref_images or input_ref_images or []
        video = input_frames if input_frames is not None else video_guide if video_guide is not None else input_video
        total, (width, height), frames = views(photos, video, int(settings["max_frames"]))
        if total < PREFIX:
            raise ValueError(f"LingBot-Map needs eight ordered views to initialize. The inputs supply {total}.")
        interval = math.ceil(total / 320)  # upstream Uniform320: predict every input, retain the prefix and selected arrivals
        capacity = PREFIX + math.ceil((total - PREFIX) / interval)
        device = runtime.execution_device(self.transformer)
        generator = torch.Generator(device=device).manual_seed(seed)
        archive = io.BytesIO() if settings["export_depth"] else None
        positions, samples, sources, poses, matrices = {}, [], [], [], []
        with ExitStack() as stack:
            stack.callback(frames.close)
            history = StreamHistory(self.transformer, capacity, height * width // 256, device)
            stack.callback(history.close)
            maps = stack.enter_context(zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1)) if archive is not None else None
            progress = stack.enter_context(PhaseProgress(total, "Reconstructing Scene", "views"))
            bar = stack.enter_context(tqdm(total=total, desc="Reconstructing Scene", unit="view", mininterval=1 / 3))
            processed = 0
            preview = None
            for arrivals in arrival_groups(total, interval):
                count = sum(n for _, n, _ in arrivals)
                names, inputs = zip(*(next(frames) for _ in range(count)))
                images = torch.stack(inputs).to(device).permute(0, 3, 1, 2)
                if preview is None:
                    preview = images[0].detach().float().cpu().clamp_(0, 1).mul_(2).sub_(1)
                codes, outputs = self.transformer(images, arrivals, history, positions)
                if not torch.stack([tensor.isfinite().all() for pair in outputs for tensor in pair]).all().item():
                    raise ValueError("LingBot-Map produced non-finite depth or confidence for these views.")
                # Keep each camera matrix product at the same shape as its original arrival.
                pose, intr = cameras(codes, width, height)
                if processed == 0:
                    anchor = torch.linalg.inv(pose[0])
                pose = torch.cat([anchor @ part for part in pose.split([n for _, n, _ in arrivals])])
                poses.append(pose.cpu())
                matrices.append(intr.cpu())
                for i, (depth, conf) in enumerate(outputs):
                    idx = processed + i
                    sources.append(names[i])
                    max_points = int(settings["max_points"])
                    budget = max_points // total + int(idx < max_points % total)
                    samples.append(sample_view(depth, conf, images[i].permute(1, 2, 0), pose[i], intr[i], settings["confidence"], budget, generator))
                    if maps is not None:
                        for key, tensor in (("depth", depth), ("confidence", conf)):
                            with maps.open(f"{key}_{idx:06d}.npy", "w", force_zip64=True) as target:
                                np.lib.format.write_array(target, tensor.cpu().numpy(), allow_pickle=False)
                    check_abort()
                del images, inputs, codes, outputs, depth, conf
                processed += count
                bar.update(count)
                progress.advance(count)
        positions.clear()
        set_phase_status("Exporting Scene")
        cloud = torch.cat(samples).to(device)
        if not len(cloud):
            raise ValueError("No points passed the confidence filter. Lower Minimum Point Confidence or try clearer overlapping views.")
        xyz, rgb, radius = cloud.split((3, 3, 1), -1)
        splats = points_to_splats(xyz, rgb, scale=radius)
        ply = splats_to_ply(splats["means"], splats["scales"], splats["rotations"], splats["opacities"], splats["sh_dc"])
        intr = torch.cat(matrices)
        points_ply = write_points_ply(xyz, rgb)
        camera_data = cameras_json(intr, torch.cat(poses), (height, width), sources, units="relative scale")
        if archive is not None:
            depth_data = archive.getvalue()
        else:
            depth_data = None
        companion = pack_scene_archive(ply, points_ply, camera_data, sources, (width, height), settings, depth_data)
        set_phase_status("Preparing Scene Preview")
        if preview is None:
            raise ValueError("LingBot-Map did not produce an input view to use for the scene preview.")
        return {"x": preview[:, None], "side_files": {".lingbot.zip": companion}}


def pack_scene_archive(scene_ply, points_ply, camera_data, sources, image_size, settings, depth_data=None):
    """Bundle one validated model companion with a small provenance manifest."""
    from .lingbot_handler import REPO, REVISION

    output = io.BytesIO()
    manifest = {
        "format": "lingbot-map2-scene",
        "version": 1,
        "model_repo": REPO,
        "model_revision": REVISION,
        "license": "CC BY-NC 4.0; see the bundled license and third-party notices.",
        "image_size": {"width": int(image_size[0]), "height": int(image_size[1])},
        "views": list(sources),
        "settings": {key: settings[key] for key in ("max_frames", "max_points", "confidence", "export_depth") if key in settings},
        "files": ["scene.ply", "points.ply", "cameras.json"] + (["depth_confidence.npz"] if depth_data is not None else []),
    }
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as bundle:
        bundle.writestr("scene.ply", scene_ply)
        bundle.writestr("points.ply", points_ply)
        bundle.writestr("cameras.json", camera_data)
        if depth_data is not None:
            bundle.writestr("depth_confidence.npz", depth_data)
        bundle.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
    return output.getvalue()
