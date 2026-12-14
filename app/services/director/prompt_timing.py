"""Validation helpers for clip-local visual timecodes in Director prompts."""

from __future__ import annotations

import math
import re
from typing import Any


_AT_TIME_RE = re.compile(r"\bAt\s+(?P<value>[^\s,;!?]+)", re.IGNORECASE)
_TIME_LIKE_RE = re.compile(r"^-?(?:\d+|mm|\?{2,})[:.]", re.IGNORECASE)
_LOCAL_TIMECODE_RE = re.compile(
    r"^(?P<minutes>\d{2,}):(?P<seconds>\d{2})(?:\.(?P<fraction>\d{1,3}))?$"
)
_SHOT_MARKER_RE = re.compile(r"\[Shot\s+(?P<number>\d+)\]", re.IGNORECASE)
_SINGLE_TAKE_REQUEST_RE = re.compile(
    r"\b(?:(?:one|a single|single)\s+(?:uninterrupted|continuous|unbroken)\s+"
    r"(?:camera\s+)?(?:take|shot)|(?:a single|single)\s+(?:camera\s+)?(?:take|shot)|"
    r"one\s+(?:camera\s+)?(?:take|shot\s+per\s+clip)|"
    r"without\s+(?:any\s+)?(?:cuts|edits)|"
    r"no\s+(?:internal\s+)?cuts)\b",
    re.IGNORECASE,
)
_DUPLICATED_ZERO_FRACTION_RE = re.compile(
    r"^(?P<base>\d{2,}:(?:[0-5]\d)\.\d{1,3})\.000$"
)
_DIALOGUE_TAG_RE = re.compile(r"<d\b[^>]*>.*?</d\s*>", re.IGNORECASE | re.DOTALL)
_SOURCE_TIMING_LABEL_RE = re.compile(
    r"\b(?:source[ -]?(?:song|audio)|song|audio|lyrics?)\b"
    r"(?:[ \t]+(?:lyric|music|vocal|beat|entry))*[ \t]+"
    r"(?:cue|offset|time(?:code|ing)?|timestamp)[ \t]*(?::[ \t]*)?$",
    re.IGNORECASE,
)


def _mask_dialogue_tags(text: str) -> str:
    """Keep offsets stable while excluding spoken words from visual timing checks."""

    return _DIALOGUE_TAG_RE.sub(lambda match: " " * len(match.group(0)), text)


def _is_source_timing_reference(text: str, start: int) -> bool:
    """Return true when an ``At`` time belongs to an explicitly labeled cue."""

    boundaries = [
        text.rfind(marker, 0, start)
        for marker in (".", "!", "?", ";", "\n", "\r")
    ]
    sentence_start = max(boundaries, default=-1) + 1
    prefix = text[max(sentence_start, start - 160):start]
    return bool(_SOURCE_TIMING_LABEL_RE.search(prefix))


def _format_local_timecode(seconds: float) -> str:
    total_millis = max(0, round(seconds * 1000))
    minutes, remainder = divmod(total_millis, 60_000)
    return f"{minutes:02d}:{remainder / 1000:06.3f}"


def _is_leading_visual_timecode(text: str, start: int) -> bool:
    """Only remove a local cue when it clearly leads its shot or sentence."""

    boundaries = [
        text.rfind(marker, 0, start)
        for marker in (".", "!", "?", ";", "\n", "\r")
    ]
    sentence_start = max(boundaries, default=-1) + 1
    prefix = text[sentence_start:start]
    prefix = re.sub(r"\[Shot\s+\d+\]\s*$", "", prefix, flags=re.IGNORECASE)
    return not prefix.strip()


def music_video_single_take_requested(source: Any) -> bool:
    """Recognize explicit source requests for one take or shot per clip."""

    if not isinstance(source, str) or not source.strip():
        return False
    source = _mask_dialogue_tags(source)
    for match in _SINGLE_TAKE_REQUEST_RE.finditer(source):
        prefix = source[max(0, match.start() - 24):match.start()]
        if re.search(r"\b(?:not|never|avoid|no\s+need\s+for)\s+(?:a\s+)?$", prefix, re.IGNORECASE):
            continue
        return True
    return False


def music_video_single_take_issue(prompt: Any, source: Any) -> str | None:
    """Reject internal shot blocks only when the source asks for one take."""

    if (
        not isinstance(prompt, str)
        or not prompt.strip()
        or not music_video_single_take_requested(source)
    ):
        return None
    markers = list(_SHOT_MARKER_RE.finditer(_mask_dialogue_tags(prompt)))
    if not markers or (
        len(markers) == 1 and markers[0].group("number") == "1"
    ):
        return None
    return (
        "the explicit single uninterrupted take request allows one [Shot 1] "
        "block only; remove internal [Shot 2+] blocks and keep one continuous take"
    )


def normalize_music_video_visual_timecodes(
    prompt: Any,
    duration_seconds: Any = None,
) -> Any:
    """Canonicalize valid cues and remove only safely leading invalid cues.

    A form such as ``00:06.21.000`` has a valid fractional-seconds value
    followed by a redundant all-zero fraction. Preserve the first value and
    canonicalize its precision (``00:06.210``); leave other malformed forms,
    dialogue, and labeled source-audio cues untouched. When a positive clip
    duration is supplied, remove a well-formed out-of-range visual ``At`` cue
    only when it clearly leads a shot or sentence; embedded ambiguous cues are
    left for a focused repair instead.
    """

    if not isinstance(prompt, str) or not prompt:
        return prompt

    masked = _mask_dialogue_tags(prompt)
    replacements: list[tuple[int, int, str]] = []
    for match in _AT_TIME_RE.finditer(masked):
        if _is_source_timing_reference(masked, match.start()):
            continue

        start, end = match.span("value")
        token = prompt[start:end]
        prefix_len = len(token) - len(token.lstrip("([{<"))
        core_end = len(token.rstrip(".,:)]}>"))
        raw_value = token[prefix_len:core_end]
        duplicate = _DUPLICATED_ZERO_FRACTION_RE.fullmatch(raw_value)
        if not duplicate:
            continue

        base = duplicate.group("base")
        time_match = _LOCAL_TIMECODE_RE.fullmatch(base)
        if not time_match:
            continue
        fraction = (time_match.group("fraction") or "").ljust(3, "0")
        canonical = (
            f"{time_match.group('minutes')}:{time_match.group('seconds')}.{fraction}"
        )
        replacement = token[:prefix_len] + canonical + token[core_end:]
        replacements.append((start, end, replacement))

    for start, end, replacement in reversed(replacements):
        prompt = prompt[:start] + replacement + prompt[end:]

    try:
        duration = float(duration_seconds)
    except (TypeError, ValueError, OverflowError):
        duration = math.nan
    if not math.isfinite(duration) or duration <= 0:
        return prompt

    masked = _mask_dialogue_tags(prompt)
    removals: list[tuple[int, int]] = []
    for match in _AT_TIME_RE.finditer(masked):
        if _is_source_timing_reference(masked, match.start()):
            continue
        token = match.group("value")
        prefix_len = len(token) - len(token.lstrip("([{<"))
        core_end = len(token.rstrip(".,:)]}>"))
        raw_value = token[prefix_len:core_end]
        time_match = _LOCAL_TIMECODE_RE.fullmatch(raw_value)
        if not time_match or int(time_match.group("seconds")) >= 60:
            continue
        fraction = time_match.group("fraction") or ""
        visual_seconds = (
            int(time_match.group("minutes")) * 60
            + int(time_match.group("seconds"))
            + (int(fraction) / (10 ** len(fraction)) if fraction else 0.0)
        )
        if visual_seconds <= duration or not _is_leading_visual_timecode(
            masked, match.start(),
        ):
            continue

        end = match.end()
        while end < len(prompt) and prompt[end] in ",;:.":
            end += 1
        while end < len(prompt) and prompt[end].isspace():
            end += 1
        removals.append((match.start(), end))

    for start, end in reversed(removals):
        prompt = prompt[:start] + prompt[end:]
    return prompt


def music_video_visual_timing_issue(
    prompt: Any,
    duration_seconds: Any,
    *,
    tolerance_seconds: float = 0.0,
) -> str | None:
    """Return the first malformed or out-of-range visual timecode issue.

    Visual cut markers may use either ``[Shot N] At MM:SS[.mmm]`` or a plain
    ``At MM:SS[.mmm]`` sequence in the visual body. One to three fractional
    digits are accepted. The function ignores words
    inside H3 ``<d>`` dialogue tags and timestamps explicitly labeled as
    source-song, lyric, or audio cue timing.
    """

    if not isinstance(prompt, str) or not prompt.strip():
        return None

    try:
        duration = float(duration_seconds)
    except (TypeError, ValueError, OverflowError):
        duration = math.nan
    if not math.isfinite(duration) or duration <= 0:
        duration = math.nan

    text = _mask_dialogue_tags(prompt)
    for match in _AT_TIME_RE.finditer(text):
        raw_value = match.group("value").strip("([{<").rstrip(".,:)]}>")
        if not _TIME_LIKE_RE.match(raw_value):
            continue
        if _is_source_timing_reference(text, match.start()):
            continue

        time_match = _LOCAL_TIMECODE_RE.fullmatch(raw_value)
        seconds_field = int(time_match.group("seconds")) if time_match else -1
        if not time_match or seconds_field >= 60:
            if math.isfinite(duration):
                allowed_range = (
                    f" within local clip range 00:00.000–"
                    f"{_format_local_timecode(duration)}"
                )
            else:
                allowed_range = ""
            return (
                f"visual timecode '{raw_value}' is malformed; use local "
                "MM:SS or MM:SS.mmm timecodes with seconds below 60"
                f"{allowed_range}"
            )

        fraction = time_match.group("fraction") or ""
        visual_seconds = (
            int(time_match.group("minutes")) * 60
            + seconds_field
            + (int(fraction) / (10 ** len(fraction)) if fraction else 0.0)
        )
        if math.isfinite(duration) and visual_seconds > duration + max(
            0.0, float(tolerance_seconds)
        ):
            return (
                f"visual timecode {raw_value} exceeds local clip duration "
                f"{_format_local_timecode(duration)} (allowed local range "
                f"00:00.000–{_format_local_timecode(duration)})"
            )

    return None
