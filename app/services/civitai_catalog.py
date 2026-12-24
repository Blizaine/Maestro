"""Civitai browser categories and their native Maestro adapter destinations."""

from __future__ import annotations

import re

ACE_ARCHITECTURES = ("ace_step_v1", "ace_step_v1_5", "ace_step_v1_5_xl")

# Civitai groups all ACE-Step versions together. Choose a native target before
# downloading and verify the adapter's tensor dimensions before installing it.
# Some browse categories intentionally lack a native adapter destination.
# label, media, Civitai base labels, target architecture, default directory
_GROUPS = (
    ("MiniMax H3", "video", ("MiniMax H3",), "minimax_h3", "minimax_h3"),
    ("LTX Video", "video", ("LTXV",), "ltxv_13B", "ltxv"),
    ("LTX-2", "video", ("LTXV2",), "ltx2_19B", "ltx2"),
    ("LTX-2.3", "video", ("LTXV 2.3",), "ltx2_22B", "ltx2"),
    ("LTX-2.5", "video", ("LTXV 2.5",), "ltx2_25", "ltx2"),
    ("Wan 14B t2v", "video", ("Wan Video 14B t2v",), "t2v", "wan"),
    ("Wan 14B i2v 480p", "video", ("Wan Video 14B i2v 480p",), "i2v", "wan_i2v"),
    ("Wan 14B i2v 720p", "video", ("Wan Video 14B i2v 720p",), "i2v", "wan_i2v"),
    ("Wan 1.3B t2v", "video", ("Wan Video 1.3B t2v",), "t2v_1.3B", "wan_1.3B"),
    ("Wan 2.2 T2V", "video", ("Wan Video 2.2 T2V-A14B",), "t2v_2_2", "wan"),
    ("Wan 2.2 I2V", "video", ("Wan Video 2.2 I2V-A14B",), "i2v_2_2", "wan"),
    ("Wan 2.2 TI2V 5B", "video", ("Wan Video 2.2 TI2V-5B",), "ti2v_2_2", "wan_5B"),
    ("Hunyuan Video", "video", ("Hunyuan Video",), "", ""),
    ("Wan 2.5 T2V", "video", ("Wan Video 2.5 T2V",), "", ""),
    ("Wan 2.5 I2V", "video", ("Wan Video 2.5 I2V",), "", ""),
    ("CogVideoX", "video", ("CogVideoX",), "", ""),
    ("Mochi", "video", ("Mochi",), "", ""),
    ("Flux.1 Dev", "image", ("Flux.1 D",), "flux", "flux"),
    ("Flux.1 Schnell", "image", ("Flux.1 S",), "flux_schnell", "flux"),
    ("Flux.1 Krea", "image", ("Flux.1 Krea",), "flux", "flux"),
    ("Flux.1 Kontext", "image", ("Flux.1 Kontext",), "flux_dev_kontext", "flux_dev_kontext"),
    ("Flux.2 Dev", "image", ("Flux.2 D",), "flux2_dev", "flux2"),
    ("Flux.2 Klein 9B", "image", ("Flux.2 Klein 9B", "Flux.2 Klein 9B-base"), "flux2_klein_9b", "flux2_klein_9b"),
    ("Flux.2 Klein 4B", "image", ("Flux.2 Klein 4B", "Flux.2 Klein 4B-base"), "flux2_klein_4b", "flux2_klein_4b"),
    ("Flux.3 Klein", "image", ("Flux.3 Klein", "Flux.3 Klein-base"), "flux3_klein", "flux3_klein"),
    ("MOSS Image", "image", ("MOSS Image", "MOSS Image Base"), "moss_image", "moss_image"),
    ("Qwen", "image", ("Qwen",), "qwen_image_20B", "qwen"),
    ("Qwen Image 2.1", "image", ("Qwen 2", "Qwen 2.1"), "qwen_image_21_7B", "qwen21"),
    ("Krea 2", "image", ("Krea 2",), "krea2_raw", "krea2"),
    ("Krea 2 Turbo", "image", ("Krea 2 Turbo",), "krea2_turbo", "krea2"),
    ("ZImageTurbo", "image", ("ZImageTurbo",), "z_image", "z_image"),
    ("Z-Image Base", "image", ("ZImageBase",), "z_image_base", "z_image"),
    ("MiniMax H3 Image", "image", ("MiniMax H3 Image",), "h3_image", "minimax_h3_image"),
    ("Ming Image 0.1 Design", "image", ("Ming Image Design 0.1",), "ming_image_0_1_design", "ming_image"),
    ("Ming Image 0.2 Design", "image", ("Ming Image Design 0.2",), "ming_image_0_1_design", "ming_image"),
    ("Ming Image Layer", "image", ("Ming Image Design Layer 0.1",), "", ""),
    ("Ideogram 4.0", "image", ("Ideogram 4.0",), "ideogram4_fp8", "ideogram4"),
    ("Fibo 2.0", "image", ("Fibo 2.0",), "", ""),
    ("Fibo 2.0 Turbo", "image", ("Fibo 2.0 Turbo",), "", ""),
    ("HiDream O1", "image", ("HiDream-O1",), "", ""),
    ("Chroma", "image", ("Chroma",), "", ""),
    ("ACE-Step", "audio", ("ACE Audio",), "", ""),
    ("YuE2", "audio", ("YuE2",), "yue2", "yue2"),
    ("MiniMax Music 3", "audio", ("MiniMax Music 3",), "", ""),
)


def _base_key(value: str) -> str:
    return " ".join(str(value or "").casefold().split())


_BASES = {
    _base_key(base): (label, media, architecture, directory)
    for label, media, bases, architecture, directory in _GROUPS
    for base in bases
}


def adapter_architectures(base_model: str) -> tuple[str, ...]:
    """Resolve exact labels and legacy spellings without matching H3 Image as video."""
    key = _base_key(base_model)
    if key == "ace audio":
        return ACE_ARCHITECTURES
    group = _BASES.get(key)
    if group:
        return (group[2],) if group[2] else ()
    compact = re.sub(r"[^a-z0-9]", "", key.rsplit("/", 1)[-1])
    if compact == "minimaxh3":
        return ("minimax_h3",)
    if compact == "minimaxh3image":
        return ("h3_image",)
    return ()


def model_filters(checkpoint_targets) -> list[dict]:
    filters = []
    for label, media, bases, architecture, directory in _GROUPS:
        filters.append({
            "label": label,
            "media": media,
            "civitai_base": ",".join(bases),
            "default_dir": directory,
            "lora": bool(adapter_architectures(bases[0])),
            "checkpoint": any(checkpoint_targets(base) for base in bases),
        })
    # "Krea 2" is the combined view, while the Turbo entry is exact.
    for entry in filters:
        if entry["label"] == "Krea 2":
            entry["civitai_base"] = "Krea 2,Krea 2 Turbo"
    filters.insert(1, {
        "label": "LTX (All)", "media": "video", "civitai_base": "LTXV,LTXV2,LTXV 2.3,LTXV 2.5",
        "default_dir": "ltx2", "lora": True, "checkpoint": True,
    })
    return filters


def model_accepts_adapter(model_type: str, model_def: dict, base_model: str) -> bool:
    if not model_def or model_def.get("loras_disabled"):
        return False
    runtime = model_def.get("architecture", "")
    route = adapter_architectures(base_model)
    if not route:
        return False
    if route == ("minimax_h3",):
        return not model_def.get("audio_only") and (runtime == "minimax_h3" or runtime.startswith("minimax_h3_"))
    if route[0] in {"krea2_raw", "krea2_turbo"}:
        if model_def.get("krea_identity_variant"):
            return runtime.removesuffix("_edit") in route
        return runtime in {"krea2_raw", "krea2_turbo"}
    if runtime == "ming_image_0_1_design":
        # The two releases share a handler. Respect the creator's base version.
        release = str(model_def.get("ming_release") or "0.1")
        return route == (runtime,) and _base_key(base_model).endswith(release)
    if runtime == "flux":
        is_krea = model_type == "flux_krea" or (model_def.get("civitai") or {}).get("baseModel") == "Flux.1 Krea"
        return route == ("flux",) and (_base_key(base_model) == "flux.1 krea") == is_krea
    return runtime in route


def model_base_labels(model_type: str, model_def: dict, checkpoint_targets, *, checkpoint=False) -> list[str]:
    bases = []
    for _, _, labels, _, _ in _GROUPS:
        for label in labels:
            if checkpoint:
                match = any(
                    target.architecture == model_def.get("architecture")
                    and (
                        target.template_model_type == model_type
                        or (model_def.get("civitai") or {}).get("baseModel") == label
                        or model_accepts_adapter(model_type, {**model_def, "loras_disabled": False}, label)
                    )
                    for target in checkpoint_targets(label)
                )
            else:
                match = model_accepts_adapter(model_type, model_def, label)
            if match:
                bases.append(label)
    return bases


def supported_file(file: dict, *, checkpoint: bool, base_model: str) -> bool:
    # Civitai can attach workflow JSON, training data and sample media alongside
    # the weights. Only the selected model artifact can be installed.
    if file.get("type") not in (None, "", "Model"):
        return False
    name = str(file.get("name") or "").casefold()
    base = _base_key(base_model)
    if not checkpoint and base == "yue2":
        return name.endswith(".zip")
    if not checkpoint and base != "ace audio" and name.endswith(".zip"):
        return True
    if name.endswith((".safetensors", ".sft")):
        return True
    return checkpoint and base == "minimax h3" and name.endswith(".gguf")
