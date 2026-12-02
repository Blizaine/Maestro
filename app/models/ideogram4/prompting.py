"""CPU-only validation and serialization for Ideogram 4 caption prompts.

Ideogram 4 consumes a JSON caption string. This module intentionally has no
model, torch, or network dependencies so Studio, MCP, and the local inference
path can share the same prompt contract.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping


_TOP_LEVEL_KEYS = ("high_level_description", "style_description", "compositional_deconstruction")
_STYLE_KEYS_PHOTO = ("aesthetics", "lighting", "photo", "medium", "color_palette")
_STYLE_KEYS_ART = ("aesthetics", "lighting", "medium", "art_style", "color_palette")
_COMPOSITION_KEYS = ("background", "elements")
_OBJECT_KEYS = ("type", "bbox", "desc", "color_palette")
_TEXT_KEYS = ("type", "bbox", "text", "desc", "color_palette")
# The local writer generates a caption object directly. The native validator
# still checks key order, value ranges, and the rules for optional fields.
IDEOGRAM4_WRITER_SCHEMA = {
    "type": "object",
    "properties": {
        "high_level_description": {"type": "string"},
        "style_description": {"type": "object"},
        "compositional_deconstruction": {
            "type": "object",
            "properties": {
                "background": {"type": "string"},
                "elements": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["background", "elements"],
            "additionalProperties": False,
        },
    },
    "required": ["compositional_deconstruction"],
    "additionalProperties": False,
}

_HEX_COLOR = re.compile(r"#[0-9A-F]{6}\Z")
_HEX_COLOR_ANY_CASE = re.compile(r"#[0-9A-F]{6}\Z", re.IGNORECASE)
_JSON_FENCE = re.compile(r"\A```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*\Z", re.IGNORECASE | re.DOTALL)
_QUOTED_TEXT = re.compile(
    r'"(?P<double>[^"\r\n]+)"|“(?P<curly_double>[^”\r\n]+)”|'
    r"(?<!\w)'(?P<single>(?:[^'\r\n]|(?<=\w)'(?=\w))+)'(?!\w)|‘(?P<curly_single>[^’\r\n]+)’"
)
_VISIBLE_TEXT_CUE = re.compile(
    r"\b(?:(?P<role>poster|sign|banner|cover|label|card|plaque|marquee|headline|title|logo)"
    r"\s+(?:that\s+)?(?:is\s+)?"
    r"(?P<anchored_cue>titled|reading|reads|says|marked|labeled|labelled)|"
    r"(?P<plain_cue>title(?:\s+(?:is|it)|\s*:)|titled))\s*$",
    re.IGNORECASE,
)
_VISUAL_MEDIUM = re.compile(
    r"\A\s*(?:(?:create|make|design|generate|draw|render)\s+)?(?:an?\s+)?"
    r"(?P<style>(?:(?:digital|vector|cartoon|editorial|studio)\s+)?"
    r"(?P<medium>illustration|drawing|sketch|watercolou?r|oil painting|painting|"
    r"collage|pixel art|screen print|photograph|photo|photography|3d render))\b",
    re.IGNORECASE,
)
_STYLE_DIRECTIVE = re.compile(
    r"(?:^|[.,;\n])\s*(?:style\s*:\s*(?P<label>[^.,;!?\n]{1,100})|"
    r'(?P<suffix>[^.,;!?\n"“”]{1,100}\bstyle))\s*(?=[.,;!?\n]|$)',
    re.IGNORECASE,
)
_THREE_DIMENSIONAL_STYLE = re.compile(r"\b(?:3[- ]?d|cgi)\b", re.IGNORECASE)
_COLOR_PALETTE = re.compile(r"(?:^|[,;\n])\s*([^,;.!?\n]{1,100}\bcolou?r\s+palette)\b", re.IGNORECASE)
_LIGHTING = re.compile(r"(?:^|[,;\n])\s*([^,;.!?\n]{1,100}\b(?:lighting|light))\b", re.IGNORECASE)
_EXPLICIT_PLACEMENT = re.compile(
    r"\b(?:top|bottom|left|right|center(?:ed)?|centre(?:d)?|middle|upper|lower|above|below|"
    r"beside|overlap(?:ping)?|behind|full[- ]bleed|vertically|stacked|multi[- ]?line|"
    r"(?:two|three|multiple)\s+lines|vertical\s+(?:text|title|lettering)|"
    r"(?:text|title|lettering)\s+(?:is\s+)?vertical)\b",
    re.IGNORECASE,
)
_BACKGROUND = re.compile(
    r"\b(?:in|against|within|inside|beneath|under|over|across|above)\s+"
    r"(?P<place>(?:(?:a|an|the)\s+)?[^,.;!?]*?\b(?:scene|setting|environment|landscape|backdrop)\b)",
    re.IGNORECASE,
)
_ACTION_PLACE = re.compile(
    r"\b(?:flying|floating|swimming|sailing|walking|running|standing|sitting|resting|soaring)\s+"
    r"(?:over|through|in|across|under|above|beneath)\s+"
    r"(?P<place>(?:a|an|the)\s+[^,.;!?]+)",
    re.IGNORECASE,
)
_SUBJECT_CUE = re.compile(r"\b(?:featuring|depicting|showing|illustrating|centered on|focused on)\s+", re.IGNORECASE)
_DESIGN_DETAIL = re.compile(r"\b(?:movie\s+title|text|lettering|typography|color\s+palette|palette)\b", re.IGNORECASE)
_TITLE_FONT = re.compile(
    r"\b(?:movie\s+)?title\b[^.;!?]*?\b(?:in|with)\s+(?P<look>[^.;!?]*?\b(?:font|typeface))",
    re.IGNORECASE,
)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _strip_json_fence(text: str) -> str:
    stripped = text.strip()
    match = _JSON_FENCE.fullmatch(stripped)
    return match.group(1).strip() if match else stripped


def _error(path: str, detail: str) -> ValueError:
    return ValueError(f"{path}: {detail}")


def _check_keys(
    value: Mapping[str, Any],
    *,
    allowed: tuple[str, ...],
    required: tuple[str, ...],
    order: tuple[str, ...] | None,
    path: str,
) -> None:
    unknown = [key for key in value if key not in allowed]
    if unknown:
        raise _error(path, f"unsupported key(s): {', '.join(repr(key) for key in unknown)}")
    missing = [key for key in required if key not in value]
    if missing:
        raise _error(path, f"missing required key(s): {', '.join(missing)}")
    if order is not None:
        expected = tuple(key for key in order if key in value)
        actual = tuple(value)
        if actual != expected:
            raise _error(path, f"keys must be ordered as {', '.join(expected)}")


def _check_string(value: Any, path: str) -> None:
    if not isinstance(value, str):
        raise _error(path, f"expected a string, got {type(value).__name__}")


def _check_palette(value: Any, path: str, maximum: int) -> None:
    if not isinstance(value, list):
        raise _error(path, "expected a list of uppercase #RRGGBB strings")
    if len(value) > maximum:
        raise _error(path, f"supports at most {maximum} colors")
    for index, color in enumerate(value):
        if not isinstance(color, str) or not _HEX_COLOR.fullmatch(color):
            raise _error(f"{path}[{index}]", "expected an uppercase #RRGGBB color")


def _validate_caption(caption: Any) -> dict[str, Any]:
    if not isinstance(caption, dict):
        raise _error("root", f"expected a JSON object, got {type(caption).__name__}")
    _check_keys(
        caption,
        allowed=_TOP_LEVEL_KEYS,
        required=("compositional_deconstruction",),
        order=None,
        path="root",
    )

    if "high_level_description" in caption:
        _check_string(caption["high_level_description"], "high_level_description")

    style = caption.get("style_description")
    if "style_description" in caption:
        if not isinstance(style, dict):
            raise _error("style_description", "expected an object")
        has_photo = "photo" in style
        has_art_style = "art_style" in style
        if has_photo == has_art_style:
            raise _error("style_description", "include exactly one of 'photo' or 'art_style'")
        style_order = _STYLE_KEYS_PHOTO if has_photo else _STYLE_KEYS_ART
        _check_keys(
            style,
            allowed=("aesthetics", "lighting", "photo", "medium", "art_style", "color_palette"),
            required=("aesthetics", "lighting", "medium", "photo" if has_photo else "art_style"),
            order=style_order,
            path="style_description",
        )
        for key in ("aesthetics", "lighting", "medium", "photo", "art_style"):
            if key in style:
                _check_string(style[key], f"style_description.{key}")
        if "color_palette" in style:
            _check_palette(style["color_palette"], "style_description.color_palette", 16)

    composition = caption["compositional_deconstruction"]
    if not isinstance(composition, dict):
        raise _error("compositional_deconstruction", "expected an object")
    _check_keys(
        composition,
        allowed=_COMPOSITION_KEYS,
        required=_COMPOSITION_KEYS,
        order=_COMPOSITION_KEYS,
        path="compositional_deconstruction",
    )
    _check_string(composition["background"], "compositional_deconstruction.background")
    elements = composition["elements"]
    if not isinstance(elements, list):
        raise _error("compositional_deconstruction.elements", "expected a list")

    for index, element in enumerate(elements):
        path = f"compositional_deconstruction.elements[{index}]"
        if not isinstance(element, dict):
            raise _error(path, "expected an object")
        element_type = element.get("type")
        if element_type not in ("obj", "text"):
            raise _error(f"{path}.type", "expected 'obj' or 'text'")
        required = ("type", "desc") if element_type == "obj" else ("type", "text", "desc")
        order = _OBJECT_KEYS if element_type == "obj" else _TEXT_KEYS
        _check_keys(
            element,
            allowed=("type", "bbox", "text", "desc", "color_palette"),
            required=required,
            order=order,
            path=path,
        )
        _check_string(element["desc"], f"{path}.desc")
        if element_type == "text":
            _check_string(element["text"], f"{path}.text")
        if "bbox" in element:
            bbox = element["bbox"]
            if (
                not isinstance(bbox, list)
                or len(bbox) != 4
                or any(type(value) is not int or not 0 <= value <= 1000 for value in bbox)
            ):
                raise _error(f"{path}.bbox", "expected [y_min, x_min, y_max, x_max] integer coordinates in 0..1000")
            if bbox[0] > bbox[2] or bbox[1] > bbox[3]:
                raise _error(f"{path}.bbox", "minimum coordinates must not exceed maximum coordinates")
        if "color_palette" in element:
            _check_palette(element["color_palette"], f"{path}.color_palette", 5)

    return caption


def validate_ideogram4_caption(prompt: str) -> dict[str, Any]:
    """Parse and validate one native Ideogram 4 JSON caption.

    A complete optional Markdown JSON fence is accepted. All caption values,
    including user-authored text and bbox coordinates, are returned unchanged.
    """
    _, caption = _parse_caption(prompt)
    return _validate_caption(caption)


def _parse_caption(prompt: str) -> tuple[str, Any]:
    if not isinstance(prompt, str):
        raise _error("root", "caption must be supplied as text")
    raw = _strip_json_fence(prompt)
    try:
        caption = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as error:
        raise _error("root", f"invalid JSON caption ({error.msg} at line {error.lineno}, column {error.colno})") from error
    except ValueError as error:
        raise _error("root", str(error)) from error
    return raw, caption


def clean_ideogram4_caption(prompt: str) -> str:
    """Validate and unwrap an enhancer caption while preserving its newlines."""
    raw = _strip_json_fence(prompt)
    validate_ideogram4_caption(raw)
    return raw


def _reorder_writer_mapping(value: dict[str, Any], order: tuple[str, ...]) -> dict[str, Any]:
    """Put known fields in native schema order without dropping unknown fields."""
    reordered = {key: value[key] for key in order if key in value}
    reordered.update({key: item for key, item in value.items() if key not in order})
    return reordered


def _normalize_writer_palette(container: dict[str, Any]) -> None:
    """Normalize only unambiguous color representations from the caption writer."""
    palette = container.get("color_palette")
    if isinstance(palette, str) and _HEX_COLOR_ANY_CASE.fullmatch(palette):
        container["color_palette"] = [palette.upper()]
    elif isinstance(palette, list):
        container["color_palette"] = [
            color.upper() if isinstance(color, str) and _HEX_COLOR_ANY_CASE.fullmatch(color) else color
            for color in palette
        ]


def _normalize_writer_caption(caption: Any) -> Any:
    """Repair narrow writer-only representation issues before strict validation."""
    if not isinstance(caption, dict):
        return caption

    normalized = dict(caption)
    style = normalized.get("style_description")
    if isinstance(style, dict):
        style = dict(style)
        _normalize_writer_palette(style)
        style_order = _STYLE_KEYS_PHOTO if "photo" in style else _STYLE_KEYS_ART
        normalized["style_description"] = _reorder_writer_mapping(style, style_order)

    composition = normalized.get("compositional_deconstruction")
    if isinstance(composition, dict):
        composition = dict(composition)
        elements = composition.get("elements")
        if isinstance(elements, list):
            normalized_elements = []
            for element in elements:
                if isinstance(element, dict):
                    element = dict(element)
                    _normalize_writer_palette(element)
                    element_order = _TEXT_KEYS if element.get("type") == "text" else _OBJECT_KEYS
                    element = _reorder_writer_mapping(element, element_order)
                normalized_elements.append(element)
            composition["elements"] = normalized_elements
        normalized["compositional_deconstruction"] = _reorder_writer_mapping(
            composition,
            _COMPOSITION_KEYS,
        )
    return normalized


def clean_ideogram4_writer_caption(prompt: str, *, source_prompt: str = "") -> str:
    """Validate writer output, normalizing only safe schema representations.

    Preserve the writer's formatting when the caption needs no changes. A
    malformed draft is accepted only after its representation passes strict
    validation. An unplaced poster title can reuse the local poster layout.
    """
    raw, caption = _parse_caption(prompt)
    normalized = False
    try:
        _validate_caption(caption)
    except ValueError:
        caption = _normalize_writer_caption(caption)
        _validate_caption(caption)
        normalized = True
    if not _restore_default_poster_layout(caption, source_prompt) and not normalized:
        return raw
    return json.dumps(
        caption,
        ensure_ascii=False,
        indent=2 if "\n" in raw else None,
        separators=None if "\n" in raw else (",", ":"),
    )


def serialize_ideogram4_caption(caption: Mapping[str, Any]) -> str:
    """Validate and serialize a native caption in the compact form used by Ideogram."""
    if not isinstance(caption, dict):
        raise _error("root", f"expected a JSON object, got {type(caption).__name__}")
    _validate_caption(caption)
    return json.dumps(caption, separators=(",", ":"), ensure_ascii=False)


def _sentence(value: str) -> str:
    value = value.strip(" \t\r\n,;:")
    if value:
        value = value[0].upper() + value[1:]
        if value[-1] not in ".!?":
            value += "."
    return value


def _visible_text_elements(prompt: str) -> tuple[list[dict[str, str]], list[int], bool]:
    elements: list[dict[str, str]] = []
    starts: list[int] = []
    poster_title = False
    font = _TITLE_FONT.search(prompt)
    for quoted in _QUOTED_TEXT.finditer(prompt):
        cue = _VISIBLE_TEXT_CUE.search(prompt, max(0, quoted.start() - 100), quoted.start())
        if cue is None:
            continue
        text = next(value for value in quoted.groups() if value is not None)
        cue_word = cue.group("anchored_cue") or cue.group("plain_cue") or ""
        role = (cue.group("role") or "").lower()
        is_title = cue_word.lower().startswith("title") or role in ("poster", "title")
        if is_title:
            description = "The exact visible title"
            if role == "poster":
                description += " on the poster"
                poster_title = True
        elif role:
            description = f"The exact visible wording on the {role}"
        else:
            description = "The exact visible wording"
        if font and is_title:
            description += f", in {font.group('look').strip(' ,')}"
        elements.append({"type": "text", "text": text, "desc": _sentence(description)})
        starts.append(cue.start("anchored_cue" if role else "plain_cue"))
    return elements, starts, poster_title


def _style_description(prompt: str, explicit_style: str) -> dict[str, str] | None:
    medium = _VISUAL_MEDIUM.match(prompt)
    if medium is None and not explicit_style:
        return None
    palette = _COLOR_PALETTE.search(prompt)
    lighting = _LIGHTING.search(prompt)
    style = {
        "aesthetics": _sentence(palette[1]) if palette else "",
        "lighting": _sentence(lighting[1]) if lighting else "",
    }
    form = medium["medium"].lower() if medium else ""
    treatment = explicit_style or _sentence(medium["style"])
    if _THREE_DIMENSIONAL_STYLE.search(explicit_style):
        form = "3D render"
    if form in ("photo", "photograph", "photography"):
        return {**style, "photo": treatment, "medium": "photograph"}
    return {**style, "medium": form, "art_style": treatment}


def _background_description(prompt: str) -> tuple[str, int | None]:
    match = _BACKGROUND.search(prompt) or _ACTION_PLACE.search(prompt)
    if match is None:
        return "Unspecified background.", None
    place = match.group("place")
    return _sentence(place), match.start()


def _object_description(prompt: str, text_starts: list[int], background_start: int | None) -> str:
    subject = _SUBJECT_CUE.search(prompt)
    start = subject.end() if subject else 0
    stops = [len(prompt)]
    if background_start is not None and background_start > start:
        stops.append(background_start)
    detail = _DESIGN_DETAIL.search(prompt, start)
    if detail:
        stops.append(detail.start())
    stops.extend(position for position in text_starts if position > start)
    end = min(stops)
    description = prompt[start:end].strip(" \t\r\n,;:")
    if not subject and text_starts:
        description = re.sub(r"\b(?:that|which|is)\s*$", "", description, flags=re.IGNORECASE).rstrip()
    if not description:
        return "The main subject described above."
    if len(description) > 240:
        return "The main subject described in the high-level description."
    return _sentence(description)


def prepare_ideogram4_prompt(prompt: str, *, compact: bool = False) -> str:
    """Return a model-ready JSON caption, structuring plain prose without a writer.

    Ideogram's upstream CLI uses hosted Magic Prompt for this plain-text path.
    Maestro preserves the brief, extracts stated style and composition, and
    supplies a simple layout for an otherwise unplaced poster title. The
    compact form preserves the full brief when layout fields exceed the
    text encoder's token budget.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise _error("root", "a non-empty prompt is required")
    stripped = prompt.strip()
    if stripped.startswith("{") or stripped.startswith("```"):
        return serialize_ideogram4_caption(validate_ideogram4_caption(stripped))
    if compact:
        return serialize_ideogram4_caption({
            "high_level_description": prompt,
            "compositional_deconstruction": {"background": "", "elements": []},
        })
    text_elements, text_starts, poster_title = _visible_text_elements(stripped)
    background, background_start = _background_description(stripped)
    subject = _object_description(stripped, text_starts, background_start)
    style_directive = _STYLE_DIRECTIVE.search(stripped)
    explicit_style = _sentence(style_directive["label"] or style_directive["suffix"]) if style_directive else ""
    style = _style_description(stripped, explicit_style)
    elements = [{"type": "obj", "desc": subject}, *text_elements]
    if poster_title and len(text_elements) == 1 and not _EXPLICIT_PLACEMENT.search(stripped):
        # Leave a poster heading above its subject when no placement was specified.
        elements = [
            {"type": "text", "bbox": [100, 85, 280, 915], **text_elements[0]},
            {"type": "obj", "bbox": [350, 95, 910, 905], "desc": subject},
        ]
        if explicit_style:
            elements.reverse()
    caption = {"high_level_description": prompt}
    if explicit_style:
        # Give explicit style directions and the named subject priority in the
        # native caption, and keep the full brief for all other details.
        lead = f"{subject} {explicit_style}" if _SUBJECT_CUE.search(stripped) else explicit_style
        caption["high_level_description"] = f"{lead} {prompt}"
        caption["style_description"] = style
    caption["compositional_deconstruction"] = {"background": background, "elements": elements}
    if style is not None and not explicit_style:
        caption["style_description"] = style
    return serialize_ideogram4_caption(caption)


def _restore_default_poster_layout(caption: dict[str, Any], source_prompt: str) -> bool:
    source = source_prompt.strip()
    if not source or source.startswith(("{", "```")):
        return False
    source_caption = json.loads(prepare_ideogram4_prompt(source_prompt))
    defaults = {
        element["type"]: element
        for element in source_caption["compositional_deconstruction"]["elements"]
        if "bbox" in element
    }
    if "text" not in defaults:
        return False
    elements = caption["compositional_deconstruction"]["elements"]
    titles = [index for index, element in enumerate(elements) if element["type"] == "text"]
    if len(titles) != 1:
        return False
    title_index = titles[0]
    title = elements[title_index]
    if title["text"] != defaults["text"]["text"]:
        return False
    box = title.get("bbox")
    if box and 2 * (box[3] - box[1]) >= box[2] - box[0]:
        return False

    # A very tall, narrow box can repeat or split a normally horizontal
    # title. Use the standard title box and give an unplaced subject room.
    elements[title_index] = _reorder_writer_mapping({**title, "bbox": defaults["text"]["bbox"]}, _TEXT_KEYS)
    if len(elements) == 2:
        subject_index = 1 - title_index
        subject = elements[subject_index]
        if "bbox" not in subject:
            elements[subject_index] = _reorder_writer_mapping(
                {**subject, "bbox": defaults["obj"]["bbox"]}, _OBJECT_KEYS,
            )
    return True

