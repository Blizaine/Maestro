"""Bounded local SAM 3.1 image segmentation for Studio Image Edit."""
from __future__ import annotations

import base64
import gc
import io
import math
import os
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from urllib.parse import parse_qsl, unquote, urlsplit

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


MAX_PREVIEW_EDGE = 768
SAM3_IMAGE_SIZE = 1008
MAX_SOURCE_BYTES = 32 * 1024 * 1024
MAX_SOURCE_PIXELS = 40_000_000
MAX_POINTS = 16
DISCOVERY_GRID_SIZE = 8
DISCOVERY_CHUNK_SIZE = 8
MAX_DISCOVERY_MASKS = 24
MAX_POINT_MASKS = 3
MIN_MASK_SCORE = 0.15
MIN_MASK_AREA = 0.00001
MAX_MASK_AREA = 0.995
MASK_DUPLICATE_IOU = 0.93


class StudioImageSelectionError(ValueError):
    """An actionable image selection error with an HTTP status for the route."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ManagedImageSource:
    kind: str
    filename: str
    workspace: str | None = None


@dataclass(frozen=True)
class _MaskCandidate:
    mask: np.ndarray
    score: float
    constraints: tuple[tuple[float, float, int], ...]


def parse_managed_source_url(raw_url: object) -> ManagedImageSource:
    """Accept only the same-origin managed file URLs already served by Maestro."""
    if (
        not isinstance(raw_url, str)
        or not raw_url
        or len(raw_url) > 4096
        or raw_url != raw_url.strip()
        or any(ord(character) < 32 for character in raw_url)
    ):
        raise StudioImageSelectionError("Choose a valid Maestro image URL.")
    try:
        parsed = urlsplit(raw_url)
    except ValueError:
        raise StudioImageSelectionError("Choose a valid Maestro image URL.") from None
    if parsed.scheme or parsed.netloc or parsed.fragment or not parsed.path.startswith("/"):
        raise StudioImageSelectionError("Use an image from this Maestro workspace or its uploads.")

    if parsed.path.startswith("/api/v1/file/"):
        kind = "file"
        encoded_name = parsed.path[len("/api/v1/file/"):]
        query = parse_qsl(parsed.query, keep_blank_values=True, strict_parsing=False)
        if not query:
            workspace = None
        else:
            if len(query) != 1 or query[0][0] != "workspace" or not query[0][1]:
                raise StudioImageSelectionError("A Maestro file URL can include only one workspace value.")
            workspace = query[0][1]
            if (
                not workspace.strip()
                or workspace in {".", ".."}
                or any(character in workspace for character in ("/", "\\", "\0"))
            ):
                raise StudioImageSelectionError("Choose a valid workspace in the image URL.")
    elif parsed.path.startswith("/api/v1/uploads/"):
        kind = "upload"
        encoded_name = parsed.path[len("/api/v1/uploads/"):]
        workspace = None
        if parsed.query:
            raise StudioImageSelectionError("Upload image URLs must not include a query string.")
    else:
        raise StudioImageSelectionError("Use an image from this Maestro workspace or its uploads.")

    try:
        filename = unquote(encoded_name, errors="strict")
    except (UnicodeDecodeError, ValueError):
        raise StudioImageSelectionError("The image URL contains an invalid filename.") from None
    if (
        not filename
        or filename.startswith("/")
        or "\\" in filename
        or "\0" in filename
        or any(part in {"", ".", ".."} for part in filename.split("/"))
    ):
        raise StudioImageSelectionError("The image URL contains an invalid filename.")
    if kind == "upload" and "/" in filename:
        raise StudioImageSelectionError("Upload image URLs must name a single file.")
    return ManagedImageSource(kind=kind, filename=filename, workspace=workspace)


def validate_segment_request(body: object) -> tuple[str, list[tuple[float, float, int]]]:
    """Validate the small, explicit request contract before image/model work."""
    if not isinstance(body, dict):
        raise StudioImageSelectionError("Send an image segmentation request.")
    mode = body.get("mode")
    if not isinstance(mode, str) or mode not in {"point", "discover"}:
        raise StudioImageSelectionError("Choose point or discover image segmentation mode.")
    raw_points = body.get("points", [])
    if mode == "discover":
        if raw_points not in (None, []):
            raise StudioImageSelectionError("Discovery mode does not accept click points.")
        return mode, []
    if not isinstance(raw_points, list) or not raw_points:
        raise StudioImageSelectionError("Add a positive point on the object to segment it.")
    if len(raw_points) > MAX_POINTS:
        raise StudioImageSelectionError(f"Use at most {MAX_POINTS} points for one object.")

    points: list[tuple[float, float, int]] = []
    for point in raw_points:
        if not isinstance(point, dict):
            raise StudioImageSelectionError("Each point needs x, y, and label values.")
        x = point.get("x")
        y = point.get("y")
        label = point.get("label")
        if (
            isinstance(x, bool)
            or not isinstance(x, (int, float))
            or not math.isfinite(float(x))
            or isinstance(y, bool)
            or not isinstance(y, (int, float))
            or not math.isfinite(float(y))
            or not (0.0 <= float(x) <= 1.0)
            or not (0.0 <= float(y) <= 1.0)
        ):
            raise StudioImageSelectionError("Point coordinates must be finite values from 0 to 1.")
        if type(label) is not int or label not in (0, 1):
            raise StudioImageSelectionError("Point labels must be 1 for inside or 0 for outside.")
        points.append((float(x), float(y), label))
    if not any(label == 1 for _, _, label in points):
        raise StudioImageSelectionError("Add at least one positive point on the object.")
    return mode, points


def _load_preview_image(source_path: str | os.PathLike[str]) -> tuple[Image.Image, tuple[str, int, int, int]]:
    try:
        stat = os.stat(source_path)
    except OSError:
        raise StudioImageSelectionError("The selected image is missing. Load it again.", 404) from None
    if not os.path.isfile(source_path):
        raise StudioImageSelectionError("The selected image is missing. Load it again.", 404)
    if stat.st_size > MAX_SOURCE_BYTES:
        raise StudioImageSelectionError("This image is larger than the 32 MB segmentation limit.")
    try:
        with Image.open(source_path) as source:
            width, height = source.size
            if width <= 0 or height <= 0 or width * height > MAX_SOURCE_PIXELS:
                raise StudioImageSelectionError("This image is larger than the 40 megapixel segmentation limit.")
            oriented = ImageOps.exif_transpose(source).convert("RGB")
    except StudioImageSelectionError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise StudioImageSelectionError("The selected file is not a readable image.") from None
    width, height = oriented.size
    scale = min(1.0, MAX_PREVIEW_EDGE / max(width, height))
    if scale < 1.0:
        size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        preview = oriented.resize(size, Image.Resampling.LANCZOS)
        oriented.close()
    else:
        preview = oriented
    key = (
        os.path.normcase(os.path.realpath(source_path)),
        int(stat.st_mtime_ns),
        int(stat.st_size),
        int(preview.width * 1_000_000 + preview.height),
    )
    return preview, key


def _point_pixel(point: tuple[float, float, int], width: int, height: int) -> tuple[int, int]:
    x, y, _label = point
    return int(round(x * (width - 1))), int(round(y * (height - 1)))


def _candidate_mask(mask, width: int, height: int) -> np.ndarray | None:
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    array = np.asarray(mask)
    if array.shape != (height, width):
        return None
    return array > 0


def _mask_iou(left: np.ndarray, right: np.ndarray) -> float:
    intersection = int(np.count_nonzero(left & right))
    union = int(np.count_nonzero(left | right))
    return intersection / union if union else 0.0


def _satisfies_points(mask: np.ndarray, constraints: tuple[tuple[float, float, int], ...]) -> bool:
    height, width = mask.shape
    for point in constraints:
        x, y = _point_pixel(point, width, height)
        if bool(mask[y, x]) != (point[2] == 1):
            return False
    return True


def _add_candidate(
    selected: list[_MaskCandidate],
    mask,
    score: float,
    constraints: tuple[tuple[float, float, int], ...],
    *,
    width: int,
    height: int,
    limit: int,
) -> None:
    if not math.isfinite(score) or score < MIN_MASK_SCORE:
        return
    normalized = _candidate_mask(mask, width, height)
    if normalized is None:
        return
    pixels = int(np.count_nonzero(normalized))
    total = width * height
    area = pixels / total
    if pixels < max(4, int(total * MIN_MASK_AREA)) or area > MAX_MASK_AREA:
        return
    if not _satisfies_points(normalized, constraints):
        return

    candidate = _MaskCandidate(normalized, max(0.0, min(1.0, float(score))), constraints)
    for index, existing in enumerate(selected):
        if _mask_iou(existing.mask, candidate.mask) >= MASK_DUPLICATE_IOU:
            if candidate.score > existing.score:
                selected[index] = candidate
                selected.sort(key=lambda item: (-item.score, int(np.count_nonzero(item.mask))))
            return
    selected.append(candidate)
    selected.sort(key=lambda item: (-item.score, int(np.count_nonzero(item.mask))))
    if len(selected) > limit:
        del selected[limit:]


def _mask_png_base64(mask: np.ndarray) -> str:
    alpha = Image.fromarray(mask.astype(np.uint8) * 255)
    rgba = Image.new("RGBA", alpha.size, (255, 255, 255, 0))
    rgba.putalpha(alpha)
    buffer = io.BytesIO()
    rgba.save(buffer, format="PNG", optimize=True)
    alpha.close()
    rgba.close()
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _format_response(width: int, height: int, candidates: list[_MaskCandidate]) -> dict:
    total = width * height
    return {
        "width": width,
        "height": height,
        "masks": [
            {
                "png": _mask_png_base64(candidate.mask),
                "score": float(candidate.score),
                "area": float(np.count_nonzero(candidate.mask) / total),
            }
            for candidate in candidates
        ],
    }


def _sigmoid_score(logit: float) -> float:
    """SAM3.1 reports IoU logits; expose stable normalized scores to the UI."""
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exponential = math.exp(logit)
    return exponential / (1.0 + exponential)


class StudioImageSelector:
    """Lazy native SAM3.1 runtime with a one-image feature cache."""

    def __init__(self):
        self._lock = threading.RLock()
        self._torch = None
        self._predictor = None
        self._feature_key = None
        self._interactive_features = None
        self._interactive_feat_sizes = None

    def _ensure_assets(self):
        try:
            from shared import magic_mask

            magic_mask._ensure_sam3_assets()
        except Exception as error:
            raise StudioImageSelectionError(
                "SAM 3.1 image selection could not find its local checkpoint and vocabulary.",
                503,
            ) from error

    def _load_runtime(self):
        if self._predictor is not None:
            return
        try:
            import torch
            from preprocessing.sam3.preprocessor import load_sam3_mask_predictor

            old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
            old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
            predictor = None
            try:
                predictor = load_sam3_mask_predictor(
                    include_text_encoder=False,
                    postprocess_batch_size=1,
                    use_batched_grounding=False,
                    manual_model_loading=True,
                )
                predictor.bf16_context.__exit__(None, None, None)
                predictor.bf16_context = nullcontext()
            finally:
                torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
                torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
        except Exception as error:
            raise StudioImageSelectionError(
                "SAM 3.1 could not be loaded from Maestro's local checkpoint.",
                503,
            ) from error
        self._torch = torch
        self._predictor = predictor

    def _image_features(self, preview: Image.Image, key, tracker, device):
        if key != self._feature_key or self._interactive_features is None:
            torch = self._torch
            from preprocessing.sam3.model.data_misc import NestedTensor

            model_image = preview.resize(
                (SAM3_IMAGE_SIZE, SAM3_IMAGE_SIZE),
                resample=Image.Resampling.BILINEAR,
            )
            pixels = np.asarray(model_image, dtype=np.float32).copy()
            model_image.close()
            pixels = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
            pixels = (pixels / 127.5 - 1.0).to(device)
            image_batch = NestedTensor(tensors=pixels, mask=None)
            feature_output = self._predictor.model.detector.backbone.forward_image(
                image_batch,
                need_sam3_out=False,
                need_interactive_out=True,
                need_propagation_out=False,
            )
            interactive = feature_output["interactive"]
            decoder = tracker.interactive_sam_mask_decoder
            interactive["backbone_fpn"][0].tensors = decoder.conv_s0(
                interactive["backbone_fpn"][0].tensors
            )
            interactive["backbone_fpn"][1].tensors = decoder.conv_s1(
                interactive["backbone_fpn"][1].tensors
            )
            prepared = tracker._prepare_backbone_features({"interactive": interactive})[
                "interactive"
            ]
            self._interactive_features = [
                feature.detach().to("cpu") for feature in prepared["vision_feats"]
            ]
            self._interactive_feat_sizes = list(prepared["feat_sizes"])
            self._feature_key = key
        return (
            [feature.to(device) for feature in self._interactive_features],
            self._interactive_feat_sizes,
        )

    def _decode_chunk(
        self,
        tracker,
        pixel_features,
        interactive_high_res_features,
        groups,
        width,
        height,
    ):
        torch = self._torch
        batch_size = len(groups)
        max_points = max(len(group) for group in groups)
        point_coords = torch.zeros(
            (batch_size, max_points, 2),
            dtype=torch.float32,
            device=pixel_features.device,
        )
        point_labels = torch.full(
            (batch_size, max_points),
            -1,
            dtype=torch.int32,
            device=pixel_features.device,
        )
        for batch_index, group in enumerate(groups):
            for point_index, (x, y, label) in enumerate(group):
                point_coords[batch_index, point_index, 0] = x * (SAM3_IMAGE_SIZE - 1)
                point_coords[batch_index, point_index, 1] = y * (SAM3_IMAGE_SIZE - 1)
                point_labels[batch_index, point_index] = label

        output = tracker._forward_sam_heads(
            backbone_features=pixel_features,
            point_inputs={"point_coords": point_coords, "point_labels": point_labels},
            interactive_high_res_features=interactive_high_res_features,
            multimask_output=True,
            multiplex_state=None,
            objects_to_interact=list(range(batch_size)),
        )
        logits = output["high_res_multimasks"].float()
        logits = torch.nn.functional.interpolate(
            logits.reshape(batch_size * logits.shape[1], 1, *logits.shape[-2:]),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).reshape(batch_size, -1, height, width)
        masks = (logits > 0).detach().cpu().numpy()
        scores = output["ious"].float().detach().cpu().numpy()
        return masks, scores

    def _run(self, mode, points, preview, key, device):
        width, height = preview.size
        if mode == "point":
            groups = [points]
            chunk_groups = [groups]
            limit = MAX_POINT_MASKS
        else:
            coordinates = [
                ((column + 0.5) / DISCOVERY_GRID_SIZE,
                 (row + 0.5) / DISCOVERY_GRID_SIZE,
                 1)
                for row in range(DISCOVERY_GRID_SIZE)
                for column in range(DISCOVERY_GRID_SIZE)
            ]
            groups = [[point] for point in coordinates]
            chunk_groups = [groups[start:start + DISCOVERY_CHUNK_SIZE]
                            for start in range(0, len(groups), DISCOVERY_CHUNK_SIZE)]
            limit = MAX_DISCOVERY_MASKS

        tracker = self._predictor.model.tracker.model
        vision_feats, feat_sizes = self._image_features(preview, key, tracker, device)
        pixel_features = tracker._get_interactive_pix_mem(vision_feats, feat_sizes)
        interactive_high_res_features = [
            feature.permute(1, 2, 0).reshape(
                feature.size(1), feature.size(2), *feature_size
            )
            for feature, feature_size in zip(vision_feats[:-1], feat_sizes[:-1])
        ]
        selected: list[_MaskCandidate] = []
        for chunk in chunk_groups:
            masks, scores = self._decode_chunk(
                tracker,
                pixel_features,
                interactive_high_res_features,
                chunk,
                width,
                height,
            )
            for group_index, group in enumerate(chunk):
                constraints = tuple(group)
                if group_index >= len(masks) or group_index >= len(scores):
                    continue
                for mask_index, mask in enumerate(masks[group_index]):
                    if mask_index >= len(scores[group_index]):
                        continue
                    _add_candidate(
                        selected,
                        mask,
                        _sigmoid_score(float(scores[group_index][mask_index])),
                        constraints,
                        width=width,
                        height=height,
                        limit=limit,
                    )
        return _format_response(width, height, selected)

    def segment(self, source_path, mode, points, gpu_lock=None):
        with self._lock:
            preview, key = _load_preview_image(source_path)
            try:
                self._ensure_assets()
                if gpu_lock is None or not gpu_lock.acquire(blocking=False):
                    raise StudioImageSelectionError(
                        "SAM 3.1 image selection is busy while another generation is running. Try again shortly.",
                        409,
                    )
                torch = None
                try:
                    from services.ace_music_flash_runtime import release_ace_music_flash
                    release_ace_music_flash()
                    self._load_runtime()
                    torch = self._torch
                    from preprocessing.sam3.model.device_utils import (
                        accelerator_autocast,
                        get_accelerator_device,
                    )

                    device = get_accelerator_device()
                    if device.type != "cuda":
                        raise StudioImageSelectionError(
                            "SAM 3.1 image selection requires a CUDA GPU.", 503
                        )
                    free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
                    if free_bytes < 3 * 1024 * 1024 * 1024:
                        raise StudioImageSelectionError(
                            "SAM 3.1 image selection needs at least 3 GB of free GPU memory.",
                            503,
                        )
                    self._predictor.load_model_to_gpu()
                    with torch.inference_mode(), accelerator_autocast():
                        return self._run(mode, points, preview, key, device)
                except StudioImageSelectionError:
                    raise
                except RuntimeError as error:
                    if "out of memory" in str(error).casefold():
                        raise StudioImageSelectionError(
                            "SAM 3.1 ran out of GPU memory while selecting this image. Close other GPU work and retry.",
                            503,
                        ) from error
                    raise StudioImageSelectionError(
                        "SAM 3.1 could not produce masks for this image. Try another image or refine the points.",
                        500,
                    ) from error
                except Exception as error:
                    raise StudioImageSelectionError(
                        "SAM 3.1 could not produce masks for this image. Try another image or refine the points.",
                        500,
                    ) from error
                finally:
                    try:
                        if self._predictor is not None:
                            try:
                                self._predictor.unload_model_from_gpu()
                            except Exception:
                                try:
                                    self._predictor.model.to("cpu")
                                finally:
                                    if torch is not None and torch.cuda.is_available():
                                        torch.cuda.empty_cache()
                            gc.collect()
                    finally:
                        gpu_lock.release()
            finally:
                preview.close()


_DEFAULT_SELECTOR = StudioImageSelector()


def segment_image(source_path, mode: str, points, *, gpu_lock=None) -> dict:
    """Segment a validated local image under Maestro's shared GPU lock."""
    return _DEFAULT_SELECTOR.segment(source_path, mode, points, gpu_lock=gpu_lock)
