"""
Smart prompt enhancement — loads per-model guide files for the enhance LLM.

Maps model architecture/type to the appropriate prompt guide, then uses the
local LLM to rewrite the user's prompt following that guide.
"""

import os
import sys
from typing import Optional

_GUIDES_DIR = os.path.join(os.path.dirname(__file__), "llm_guides", "enhance")
_DIALECT_DIR = os.path.join(os.path.dirname(__file__), "llm_guides", "dialect")

# Map architecture prefixes to guide files
# Values can be a string (single guide) or a tuple (with_images_guide, without_images_guide)
_ARCHITECTURE_MAP = {
    # H3 Image has its own still-image guidance.
    "h3_image": ("minimax_h3_image_edit.md", "minimax_h3_image.md"),
    "hidream_o1": "hidream_o1_image.md",
    "ming_image_0_1_design": "ming_image_design.md",
    "ming_image_0_2_design": "ming_image_design.md",
    # Ideogram 4 uses its own structured caption schema, unrelated to Ming JSON.
    "ideogram4": "ideogram4.md",
    "ideogram46": ("ideogram46_edit.md", "ideogram46_generate.md"),
    "sensenova_u1": "sensenova_u1_6_image.md",

    # MiniMax H3 joint audio-video models
    "minimax_h3_ref2va": "minimax_h3_ref2va_video.md",
    "minimax_h3": "minimax_h3_video.md",

    # LTX-Video and LTX-2 have distinct visual and audio-video contracts.
    "ltx2": "ltx2_video.md",
    "ltxv": "ltxv_video.md",
    "magi2": "magi2_video.md",
    "k5_": "kandinsky5_video.md",
    "longcat_video": "longcat_video.md",
    "longcat_avatar": "longcat_avatar.md",
    "longcat_avatar_multi": "longcat_avatar.md",
    "abot_world": "abot_world_iris_video.md",
    "hy_nomas": "hy_nomas_world_video.md",

    # Wan video models
    "t2v": "wan_video.md",
    "i2v": "wan_video.md",
    "ti2v": "wan_video.md",
    "sky_df": "wan_video.md",
    "animate": "wan_control_video.md",
    "wanmove": "wan_control_video.md",
    "recam": "wan_control_video.md",
    "scail": "wan_control_video.md",
    "steadydancer": "wan_control_video.md",
    "mocha": "wan_control_video.md",
    "vace": "wan_control_video.md",
    "vace_ditto": "wan_video_edit.md",
    "vace_lynx": "wan_subject_reference_video.md",
    "vace_standin": "wan_subject_reference_video.md",
    "vace_multitalk": "wan_audio_video.md",
    "ovi": "ovi_audio_video.md",
    "ovi_1_1": "ovi_1_1_audio_video.md",
    "lucy": "wan_video_edit.md",
    "kiwi": "wan_video_edit.md",
    "multitalk": "wan_audio_video.md",
    "infinitetalk": "wan_audio_video.md",
    "phantom": "wan_subject_reference_video.md",
    "lynx": "wan_subject_reference_video.md",
    "standin": "wan_subject_reference_video.md",
    "fun_inp": "wan_video.md",
    "alpha": "wan_video.md",
    "fantasy": "wan_audio_video.md",
    "chrono": "wan_video_edit.md",
    "flf2v": "wan_video.md",
    "viggle_animate": "viggle_h3_controls.md",
    "viggle_remake_edit": "viggle_h3_controls.md",
    "viggle_remake_swap": "viggle_h3_controls.md",
    "viggle_remake_swap_aligned": "viggle_h3_controls.md",

    # Qwen image models — edit guide when reference image exists, gen guide otherwise
    "qwen_image_21": ("qwen_image_21_edit.md", "qwen_image_21_gen.md"),
    "qwen_image_edit": ("qwen_image_edit.md", "qwen_image_gen.md"),
    "qwen_image_layered": "qwen_image_layered.md",
    "qwen_image": "qwen_image_gen.md",

    # Flux 3 image models — resolve before the generic Flux-family guide.
    "flux3": ("flux3_image_edit.md", "flux3_image.md"),
    # MOSS reference editors use a natural-language edit contract; the Base
    # and SFT text-to-image models keep their native caption/layout guide.
    "moss_image_edit": "moss_image_edit.md",
    "moss_image": "moss_image.md",
    "fibo2": ("fibo2_edit.md", "fibo2_image.md"),

    # Krea 2 generation uses a caption guide; attached images or a dedicated
    # Identity Edit ID select the natural-language edit contract.
    "krea2_raw_edit": "krea2_image_edit.md",
    "krea2_turbo_edit": "krea2_image_edit.md",
    "krea2_raw": ("krea2_image_edit.md", "krea2_image.md"),
    "krea2_turbo": ("krea2_image_edit.md", "krea2_image.md"),
    # FLUX.2 distillations share the parent model's wording and reference rules.
    "flux2": ("flux_image_edit.md", "flux_image.md"),
    "pi_flux2": ("flux_image_edit.md", "flux_image.md"),
    "flux_dev_kontext_dreamomni2": "flux1_dreamomni2_image.md",
    "flux_dev_kontext": ("flux1_kontext_edit.md", "flux1_image.md"),
    "flux_dev_umo": "flux1_umo_image.md",
    "flux_dev_uso": "flux1_uso_image.md",
    "flux": "flux1_image.md",
    "z_image": "z_image.md",

    # Audio/TTS models
    "qwen3_tts": "audio_tts.md",
    "ace_step": "audio_tts.md",
    "chatterbox": "audio_tts.md",

    # Hunyuan
    "hunyuan_1_5_upsampler": "hunyuan_upsampler.md",
    "hunyuan_avatar": "hunyuan_avatar.md",
    "hunyuan_custom": "hunyuan_custom.md",
    "hunyuan_custom_audio": "hunyuan_custom.md",
    "hunyuan_custom_edit": "hunyuan_custom.md",
    "hunyuan": "hunyuan_video.md",
    "heartmula": "wan_video.md",
}

# These shared guides have instructions conditional on the matched variant.
_VARIANT_GUIDES = {
    "hunyuan_custom.md", "longcat_avatar.md",
    "viggle_h3_controls.md", "wan_control_video.md", "wan_video_edit.md",
}

# Fallback by generation mode
_MODE_FALLBACK = {
    "video": "generic_video.md",
    "image": "generic_image.md",
    "audio": "audio_tts.md",
    "avatar": "generic_video.md",
}


def model_architecture(model_type: str) -> str:
    """Return the architecture that decides which prompt rules apply.

    Imported checkpoints get IDs such as ``civitai_h3_...``, and FastH3 OmniRef
    pairs an H3 ID with the Omni architecture, so family prefixes must be
    matched against the model definition rather than the ID. Falls back to the
    ID when no definition is available.
    """
    model_type = str(model_type or "")
    # Do not import wgp here: it owns the application CLI parser. In Maestro
    # proper it is already loaded; isolated tools and tests keep the ID.
    get_model_def = getattr(sys.modules.get("wgp"), "get_model_def", None)
    if not model_type or not callable(get_model_def):
        return model_type
    try:
        model_def = get_model_def(model_type)
    except Exception:
        return model_type
    architecture = model_def.get("architecture") if isinstance(model_def, dict) else None
    return str(architecture or model_type)


def _registered_model_def(model_type: str) -> dict:
    # Reading an on-disk guide does not require starting the model engine.
    lookup = getattr(sys.modules.get("wgp"), "get_model_def", None)
    return (lookup(model_type) or {}) if callable(lookup) else {}


def moss_image_enhancement_kind(model_type: str, generation_mode: str = "image") -> Optional[str]:
    """Return the MOSS prompt contract for a registered image model.

    MOSS Base/SFT use the layout-aware text-to-image contract, while the
    separately registered edit adapters use ordered visual references and
    plain-language edits. Keep that distinction metadata-driven so extending
    the MOSS family cannot accidentally route an editor through the layout
    compiler.
    """
    model_type = str(model_type or "").strip().lower()
    if generation_mode != "image":
        return None
    try:
        model_def = _registered_model_def(model_type)
    except Exception:
        model_def = {}
    if not (
        model_type.startswith("moss_image")
        or model_def.get("architecture") == "moss_image"
    ):
        return None
    if model_def.get("moss_edit") is True or model_type.startswith("moss_image_edit"):
        return "edit"
    return "layout"


def is_minimax_h3_image_model(model_type: str) -> bool:
    return str(model_type or "").strip().lower().startswith("h3_image")


def is_ideogram4_image_model(model_type: str) -> bool:
    name = str(model_type or "").strip().lower()
    if name.startswith("ideogram46"):
        return False
    if name.startswith("ideogram4"):
        return True
    architecture = str(_registered_model_def(model_type).get("architecture") or "").lower()
    return architecture.startswith("ideogram4") and not architecture.startswith("ideogram46")


def is_ideogram46_image_model(model_type: str) -> bool:
    return str(model_type or "").strip().lower().startswith("ideogram46") or str(
        _registered_model_def(model_type).get("architecture") or ""
    ).lower().startswith("ideogram46")


def is_ming_image_design_model(model_type: str) -> bool:
    return str(model_type or "").strip().lower().startswith(("ming_image_0_1_design", "ming_image_0_2_design"))


def _load_guide(filename: str, directory: str = _GUIDES_DIR) -> Optional[str]:
    filepath = os.path.join(directory, filename)
    if os.path.isfile(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read().strip()
    return None


def get_enhance_guide(
    model_type: str,
    generation_mode: str,
    has_images: bool = False,
    *,
    model_def: dict | None = None,
    dialect: bool = False,
) -> str:
    """Get the appropriate enhancement guide for a model + mode combination.

    Resolution order (first non-empty wins):
      1. Per-model override: if the model_def carries an `enhance_guide`
         field naming a file under llm_guides/prompt_enhancer/, load
         that file. Lets specific community fine-tunes (e.g. 10Eros)
         ship their own prompt-enhancer rules without having to extend
         the architecture map below.
      2. Architecture-prefix mapping (_ARCHITECTURE_MAP), matched against
         the model definition's architecture (see model_architecture).
      3. Generation-mode fallback (_MODE_FALLBACK).
      4. Ultimate inline fallback string.

    Args:
        model_type: The model_type string (e.g., "ltx2_22B_distilled")
        generation_mode: "video", "image", "audio", "avatar"
        has_images: Whether reference/start images are attached
        model_def: Registered metadata, when already available to the caller
        dialect: Prefer an available short Director dialect guide

    Returns:
        Guide text for the LLM system prompt.
    """
    # A standalone writer or planner can resolve the bundled families
    # without importing the generation engine and its CLI.
    inline_delta = ""
    md = None
    try:
        if model_def is None:
            md = _registered_model_def(model_type)
        else:
            md = model_def
        if md:
            # 1a. Full-guide FILE override — a complete, standalone enhancer
            # guide shipped by a community fine-tune (e.g. 10Eros, Sulphur).
            # REPLACES the architecture base entirely (existing behavior).
            override = md.get("enhance_guide")
            if override:
                # Reuse the cross-domain loader so caching + path
                # resolution stays consistent with the TTS enhancer
                # path (Scenema dialogue/speech rules).
                from services.guide_loader import load_guide
                guide = load_guide("prompt_enhancer", override)
                if guide:
                    print(f"[Enhance] Loaded per-model guide: prompt_enhancer/{override} for {model_type}")
                    return guide
                print(f"[Enhance] enhance_guide={override!r} declared on {model_type} but file is empty/missing")
            # 1b. Inline generated DELTA — auto-written for CivitAI checkpoint
            # imports into the gitignored finetune JSON (model.enhance_guide_text)
            # so a possibly-mature, machine-generated guide never enters the repo.
            # Unlike (1a) this does NOT replace the base; it is APPENDED below, so
            # the architecture base still owns cinematic structure and the model
            # layer only augments vocabulary / trigger words / style.
            inline = md.get("enhance_guide_text")
            if isinstance(inline, str) and inline.strip():
                inline_delta = inline.strip()
    except Exception as e:
        # Don't let a model_def lookup failure prevent the enhancer
        # from running — fall through to architecture mapping.
        print(f"[Enhance] Per-model guide lookup failed for {model_type}: {e}")

    guide_file = None
    prefix = None
    if generation_mode == "image" and md and md.get("architecture") == "moss_image":
        # The MOSS handler gives generation and reference editors the same
        # architecture. Its edit flag also works for imported checkpoint IDs.
        guide_file = "moss_image_edit.md" if md.get("moss_edit") is True else "moss_image.md"
    else:
        # Check the registered architecture as well as the checkpoint ID so
        # imported/quantized variants inherit their parent's prompt format.
        selectors = (
            str(model_type or "").strip().lower(),
            str((md or {}).get("architecture") or "").strip().lower(),
        )
        prefix = max(
            (key for key in _ARCHITECTURE_MAP if any(selector.startswith(key) for selector in selectors)),
            key=len, default=None,
        )
        if prefix:
            entry = _ARCHITECTURE_MAP[prefix]
            guide_file = entry[0 if has_images else 1] if isinstance(entry, tuple) else entry

    base = None
    if guide_file:
        base = (_load_guide(guide_file, _DIALECT_DIR) if dialect else None) or _load_guide(guide_file)
        if base:
            print(f"[Enhance] Loaded guide: {guide_file} (has_images={has_images})")
            if guide_file in _VARIANT_GUIDES:
                base = f"{base}\n\nSelected model variant: {prefix}."

    # 3. Fallback by generation mode
    if base is None:
        fallback_file = _MODE_FALLBACK.get(generation_mode, "generic_video.md")
        base = (_load_guide(fallback_file, _DIALECT_DIR) if dialect else None) or _load_guide(fallback_file)
        if base:
            print(f"[Enhance] Loaded fallback guide: {fallback_file} for {model_type}")

    # 4. Ultimate inline fallback
    if base is None:
        base = (
            f"Rewrite the user's {generation_mode} prompt to be more detailed and specific. "
            f"Preserve their intent and dialogue. Add visual/cinematic detail. "
            f"Output ONLY the rewritten prompt."
        )

    # Layer the per-model generated delta on top of whatever base resolved.
    # The base owns structure; the delta augments it with this checkpoint's
    # trigger words / preferred prompt style. The shared video + mature
    # appendices are added by the caller (llm_service.enhance_prompt) after
    # this returns, so the final stack is: base -> model delta -> shared.
    if inline_delta:
        print(f"[Enhance] Appending inline per-model guide delta for {model_type} ({len(inline_delta)} chars)")
        base = (
            f"{base}\n\n"
            f"MODEL-SPECIFIC PROMPTING NOTES — the active checkpoint is a community "
            f"fine-tune with its own conventions. Apply these on top of the rules "
            f"above; they augment vocabulary and trigger words, they do not override "
            f"the structure or pacing rules:\n{inline_delta}"
        )

    return base
