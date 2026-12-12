"""Model registration and audio rendering for ACE Music V1 Flash."""

from __future__ import annotations

import math
import os
import re
import tempfile
import time
from types import SimpleNamespace

MODEL_TYPE = "ace_music_v1_flash"
MODEL_NAME = "ACE Music V1 Flash (Experimental)"
TERMS_KEY = "ace_music_flash_terms"
TERMS_VERSION = "6b621b4961ba8f2a276079ca3b179924eb6ac5ca"
LICENSE_URL = f"https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/{TERMS_VERSION}/LICENSE"
TERMS_REQUIRED = "Review and accept the ACE Music terms in Studio → Audio → Music before using ACE Music V1 Flash."
MAX_PROMPT_CHARACTERS = 4096
DEFAULT_DURATION = 60
MIN_DURATION = 5
MAX_DURATION = 600
SAMPLE_RATE = 48_000
FRAME_BYTES = 8
CHUNK_FRAMES = SAMPLE_RATE * 4
MAX_AUDIO_BYTES = SAMPLE_RATE * FRAME_BYTES * (MAX_DURATION + 2)
STYLE = "Warm instrumental funk at 104 BPM, muted rhythm guitar, electric bass, and tight live drums. Start with the bass groove and bring in organ stabs before the last chorus."
DEFAULT_LYRICS = "[Instrumental]"


def song_options(caption, lyrics, duration, seed):
    caption = str(caption or "").strip()
    lyrics = str(lyrics or "").strip()
    if lyrics.casefold() == "[instrumental]":
        lyrics = ""
    if not caption:
        raise ValueError("Enter a Music Caption describing how the ACE Music track should sound.")
    if len(caption) + len(lyrics) > MAX_PROMPT_CHARACTERS:
        raise ValueError("ACE Music allows 4,096 characters total for the Music Caption and lyrics.")
    try:
        seconds = float(duration or DEFAULT_DURATION)
    except (TypeError, ValueError) as error:
        raise ValueError("Enter a valid ACE Music song duration.") from error
    if not math.isfinite(seconds) or not MIN_DURATION <= seconds <= MAX_DURATION:
        raise ValueError("ACE Music song duration must be between 5 seconds and 10 minutes.")
    return {"caption": caption, "lyrics": lyrics, "duration": seconds, "seed": int(seed), "streaming": True}


def _read_track(response, cancelled):
    import soundfile as sf
    import torch

    with tempfile.SpooledTemporaryFile(max_size=2 * 1024 * 1024) as wav:
        for block in response.iter_content(256 * 1024):
            if cancelled():
                return None
            if wav.tell() + len(block) > MAX_AUDIO_BYTES:
                raise RuntimeError("ACE Music returned a track larger than the supported song duration.")
            wav.write(block)
        wav.seek(0)
        audio, rate = sf.read(wav, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE or audio.shape[0] == 0 or audio.shape[1] != 2:
        raise RuntimeError("ACE Music returned an invalid stereo track.")
    return {"x": torch.from_numpy(audio.T.copy()).unsqueeze(0), "audio_sampling_rate": rate}


class _RuntimeOffload:
    """WGP unloads tensors after each take, but releases a model on handoff."""

    def __init__(self, _model):
        pass

    def unload_all(self):
        # No per-take GPU tensors in this process. Keep the service warm.
        return None

    def release(self):
        from services.ace_music_flash_runtime import release_ace_music_flash

        release_ace_music_flash()


class AceMusicFlashPipeline:
    def __init__(self):
        self._interrupt = False
        self.transformer = SimpleNamespace(cache=None)

    def generate(
        self, input_prompt, *, alt_prompt, duration_seconds, seed,
        set_progress_status, publish_audio_preview=None, keep_audio_take=None,
        **kwargs,
    ):
        import requests

        from services.ace_music_flash_runtime import open_ace_music_flash

        options = song_options(alt_prompt, input_prompt, duration_seconds, seed)
        cancelled = lambda: bool(self._interrupt)
        try:
            with open_ace_music_flash(progress=set_progress_status, cancelled=cancelled) as base:
                with requests.Session() as client:
                    client.trust_env = False
                    return self._render(
                        client, base, options, set_progress_status,
                        publish_audio_preview, keep_audio_take,
                    )
        except InterruptedError:
            if self._interrupt:
                return None
            raise

    def _render(self, client, base, options, progress, publish, keep_take):
        def send(method, url, **kwargs):
            result = client.request(method, url, timeout=(3, 30), **kwargs)
            if not result.ok:
                detail = result.text[:300].strip()
                result.close()
                raise RuntimeError(f"ACE Music returned HTTP {result.status_code}: {detail}")
            return result

        progress("Planning song")
        with send("POST", f"{base}/api/sessions", json=options) as response:
            session = response.json()
        session_id = session.get("id", "")
        if not re.fullmatch(r"[0-9a-fA-F]{32}", session_id):
            raise RuntimeError("ACE Music did not return a valid generation session.")
        song = f"{base}/api/sessions/{session_id}"
        cursor = available = emitted = 0
        error = ""
        phase = "Planning song"
        stopped = False
        while not self._interrupt:
            if not stopped and emitted > 0 and keep_take and keep_take():
                with send("POST", f"{song}/stop", json={}):
                    pass
                stopped = True
                progress("Saving unfinished take")
            with send("GET", f"{song}/events", params={"since": cursor}) as response:
                update = response.json()
            for event in update.get("events", []):
                cursor = max(cursor, int(event["seq"]))
                kind = event["event"]
                if kind == "error":
                    error = str(event.get("message") or error)
                elif kind == "audio":
                    available = max(available, min(int(event["end"]), MAX_AUDIO_BYTES // FRAME_BYTES))
                elif kind == "metadata" and phase == "Planning song" and not stopped:
                    phase = "Generating music"
                    progress(phase)
            while publish is not None and emitted < available and not self._interrupt:
                end = min(emitted + CHUNK_FRAMES, available)
                try:
                    with send("GET", f"{song}/pcm", params={"start": emitted, "end": end, "mix": "preview"}) as response:
                        pcm = response.content
                    if len(pcm) != (end - emitted) * FRAME_BYTES:
                        raise ValueError("Unexpected PCM size")
                    publish(emitted, pcm)
                except (OSError, RuntimeError, ValueError, KeyError) as exc:
                    # Playback is optional. Preserve the native render if a preview fetch fails.
                    print(f"[ACE Music] Live preview unavailable: {exc}")
                    publish = None
                else:
                    emitted = end
            status = update.get("status")
            if status == "failed":
                raise RuntimeError(error or "ACE Music stopped before it could render a track.")
            if status in ("complete", "stopped"):
                from services.ace_music_flash_runtime import discard_ace_render_cache

                progress("Saving audio")
                with send("GET", f"{song}/wav", stream=True) as response:
                    track = _read_track(response, lambda: self._interrupt)
                if track is not None:
                    discard_ace_render_cache(base, session_id)
                return track
            time.sleep(0.2)

        # Normal cancellation discards the unfinished take. Context cleanup then
        # reclaims the service and its GPU allocation before the queue advances.
        try:
            with send("POST", f"{song}/stop", json={}):
                pass
        except (OSError, RuntimeError):
            pass
        return None


class family_handler:
    @staticmethod
    def query_supported_types():
        return [MODEL_TYPE]

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_model_family():
        return "tts"

    @staticmethod
    def query_family_infos():
        return {"tts": (200, "TTS")}

    @staticmethod
    def get_lora_dir(base_model_type, args=None, lora_root="loras"):
        return os.path.join(lora_root, MODEL_TYPE)

    @staticmethod
    def query_model_def(base_model_type, model_def):
        return {
            "group": "music",
            "audio_only": True,
            "returns_audio": True,
            "device_explicit": True,
            "external_runtime": MODEL_TYPE,
            "sliding_window": False,
            "loras_disabled": True,
            "inference_steps": False,
            "compile": False,
            "no_negative_prompt": True,
            "lock_guidance_scale": True,
            "guidance_max_phases": 0,
            "image_prompt_types_allowed": "",
            "skip_prompt_template": True,
            "prompt_class": "Lyrics",
            "music_caption_label": "Music Caption",
            "music_caption_help": "Describe the genre, instruments, mood, vocal delivery, and arrangement. Caption and lyrics can total up to 4,096 characters.",
            "music_lyrics_help": "Put section tags such as [Verse], [Chorus], and [Bridge] on separate lines.",
            "alt_prompt": {"label": "Music Caption", "placeholder": "Genre, instruments, mood, and arrangement", "lines": 4},
            "duration_slider": {
                "label": "Song duration (seconds)",
                "min": MIN_DURATION,
                "max": MAX_DURATION,
                "increment": 1,
                "default": DEFAULT_DURATION,
            },
        }

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        return []

    @staticmethod
    def load_model(
        model_filename, *args, check_cancelled=None, set_progress_status=None, **kwargs,
    ):
        from services.ace_music_flash_runtime import prepare_ace_music_flash

        prepare_ace_music_flash(
            progress=set_progress_status or print,
            cancelled=check_cancelled or (lambda: False),
        )
        return AceMusicFlashPipeline(), {"external_runtime": True, "offload_adapter": _RuntimeOffload}

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        ui_defaults.update({
            "prompt": DEFAULT_LYRICS,
            "alt_prompt": STYLE,
            "audio_prompt_type": "",
            "duration_seconds": DEFAULT_DURATION,
            "video_length": 0,
            "multi_prompts_gen_type": 2,
            "negative_prompt": "",
            "repeat_generation": 1,
        })

    @staticmethod
    def validate_generative_prompt(base_model_type, model_def, inputs, one_prompt):
        if inputs.get("activated_loras"):
            return "ACE Music V1 Flash does not support additional LoRAs."
        try:
            song_options(inputs.get("alt_prompt"), one_prompt, inputs.get("duration_seconds"), 0)
        except ValueError as error:
            return str(error)
        return None
