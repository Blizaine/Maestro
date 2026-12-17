"""Provision the pinned WanGP Qwen4 text runtime in Maestro's LLM cache."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import stat
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import quote

AUTO_ID = "maestro/qwen4-wangp-auto"
LOW_VRAM_ID = "maestro/qwen4-wangp-iq2-xs"
MODEL_IDS = (AUTO_ID, LOW_VRAM_ID)
CONTEXT_TOKENS = 65536

SOURCE_REVISION = "9dd430f6196ea11a05938323273555d2e48d5d2a"
SOURCE_DIRNAME = f"WanGP-{SOURCE_REVISION}"
SOURCE_URL = f"https://codeload.github.com/deepbeepmeep/WanGP/zip/{SOURCE_REVISION}"
SOURCE_SHA256 = "5bb65c975fe5231fb49d2a9400841bc49037fa105646d19f65c84608b828099b"
MODEL_REPO = "DeepBeepMeep/Qwen4"
MODEL_REVISION = "ace8c0a63ee529a18ff9043477a0d64ce00ad971"
MODEL_FOLDER = "Qwen4_35B_A3B"
CACHE_FOLDER = "Qwen4-WanGP"

WGP_KERNEL_VERSIONS = {"cu128": "1.6.0", "cu130": "1.7.0"}
GGUF_KERNEL_VERSION = "1.0.34"
CUDA_BUILDS = {
    ("13.0", "2.10.0", (3, 11)): ("cu130", "torch210cu130py311", "cp311"),
    ("12.8", "2.7.1", (3, 10)): ("cu128", "torch271cu128py310", "cp310"),
}
WHEEL_HASHES = {
    ("cu130", "win_amd64"): (
        "1d24cf512f1f58b3fdc190525e12b5bc1d32c9c08a0c8b516bd0424eca678c2f",
        "57c3a505ea630231d242bae7d307850c4d9af295f8f52ed5c2d9624a34eb2f03",
    ),
    ("cu130", "linux_x86_64"): (
        "f5b0244ac3713c3328103a0ffed5d67550a1b8a97b16617b66f210bd98a9f6e8",
        "db010eef2d211b051307edfebff1389c5b34d0f22bff7d44ba5bceb3697ffa9b",
    ),
    ("cu128", "win_amd64"): (
        "464229e2deea8da79e14e68fcc4bf774565a087c2af923373da7cb4e692d5529",
        "41916bd0dde33a1d5f8ae8998e4cd24458adf6d689756ef5368348756060f31b",
    ),
    ("cu128", "linux_x86_64"): (
        "1d40e7597bbe5d643ec5a37be095d43644b60e54fa09acdc4b2aa4edcf10908a",
        "d3d9a4c80be6c262e7c80e7f5734d99ed89446cbb1c363ded0a6bf725b355da1",
    ),
}

EXPERTS = {
    "IQ2_XS": "Qwen4-35B-A3B-experts-UD-IQ2_XS.gguf",
    "IQ4_XS": "Qwen4-35B-A3B-experts-UD-IQ4_XS.gguf",
    "NVFP4": "Qwen4-35B-A3B-experts-NVFP4.gguf",
}
COMMON_FILES = (
    "LICENSE",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "Qwen4-35B-A3B-base.gguf",
    "Qwen4-35B-A3B-ngram-table-IQ4_NL.gguf",
    "Qwen4-35B-A3B-uncensored-directions.safetensors",
)
DENSE_FP8 = ("Qwen4-35B-A3B-dense-FP8.gguf", "Qwen4-35B-A3B-head-FP8.gguf")
DENSE_GGUF = ("Qwen4-35B-A3B-dense-UD.gguf", "Qwen4-35B-A3B-head-Q6_K.gguf")
MTP_FILES = ("Qwen4-35B-A3B-mtp-UD.gguf", "Qwen4-35B-A3B-head-Q6_K.gguf")
DFLASH2_FILES = (
    "Qwen4_35B_A3B_DFlash2.config.json",
    "Qwen4_35B_A3B_DFlash2_int8_convrot.safetensors",
)
DFLASH2_FP8 = "Qwen4_35B_A3B_DFlash2_fp8_rows.safetensors"
FILE_SIZES = {
    "LICENSE": 11544,
    "chat_template.jinja": 11897,
    "config.json": 3831,
    "generation_config.json": 201,
    "merges.txt": 3600846,
    "tokenizer.json": 13305274,
    "tokenizer_config.json": 8645,
    "vocab.json": 6970804,
    "Qwen4-35B-A3B-base.gguf": 386995680,
    "Qwen4-35B-A3B-ngram-table-IQ4_NL.gguf": 11520258240,
    "Qwen4-35B-A3B-uncensored-directions.safetensors": 853264,
    EXPERTS["IQ2_XS"]: 10183779552,
    EXPERTS["IQ4_XS"]: 17448314080,
    EXPERTS["NVFP4"]: 18119493792,
    DENSE_FP8[0]: 1830408672,
    DENSE_FP8[1]: 509056672,
    DENSE_GGUF[0]: 1669908064,
    DENSE_GGUF[1]: 417178208,
    MTP_FILES[0]: 593888704,
    DFLASH2_FILES[0]: 2072,
    DFLASH2_FILES[1]: 544324911,
    DFLASH2_FP8: 268861648,
}

_GIB = 1024 ** 3
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_WORKER = Path(__file__).with_name("qwen4_wangp_worker.py")
_PROBE_SCRIPT = """
import json
import sys

sys.path.insert(0, sys.argv[1])
import torch
from shared.kernels import lm_parts
from shared.prompt_enhancer.config import block_drafters_supported
from shared.qtypes.gguf import get_gguf_compute_dtype

torch.cuda.set_device(int(sys.argv[2]))
device = torch.device("cuda", torch.cuda.current_device())
import llamacpp_gguf_cuda
import wgpkernels

# Exercise imports in the same isolated interpreter that will load the weights.
get_gguf_compute_dtype()
print("MAESTRO_QWEN4 " + json.dumps({
    "parts": lm_parts.available(device),
    "dflash2": bool(block_drafters_supported()),
}))
"""


@dataclass(frozen=True)
class Profile:
    quantization: str
    fast_cpu_experts: bool
    lm_parts: bool
    draft: str

    @property
    def files(self) -> tuple[str, ...]:
        names = [*COMMON_FILES, EXPERTS[self.quantization]]
        names.extend(DENSE_FP8 if self.lm_parts else DENSE_GGUF)
        # The pinned split-checkpoint loader resolves the MTP weights and head
        # before choosing the requested draft mode.
        names.extend(MTP_FILES)
        if self.draft == "dflash2":
            names.extend(DFLASH2_FILES)
            if self.lm_parts:
                names.append(DFLASH2_FP8)
        return tuple(dict.fromkeys(names))


@dataclass(frozen=True)
class Launch:
    command: list[str]
    env: dict[str, str]
    cwd: Path
    profile: Profile


def select_profile(
    model_id: str,
    *,
    vram_gib: float,
    ram_gib: float,
    compute_capability: tuple[int, int],
    lm_parts: bool,
    dflash2: bool,
    prefer_mtp: bool = False,
) -> Profile:
    if model_id not in MODEL_IDS:
        raise ValueError(f"Unknown WanGP Qwen4 profile {model_id!r}.")
    vram = int(vram_gib + 0.5)
    if vram < 8:
        raise ValueError("WanGP Qwen4 requires at least 8 GB of NVIDIA VRAM.")
    low_vram = model_id == LOW_VRAM_ID
    if low_vram or (vram < 24 and ram_gib < 31.5):
        quantization = "IQ2_XS"
    elif vram >= 24 and compute_capability[0] == 12 and lm_parts:
        quantization = "NVFP4"
    else:
        quantization = "IQ4_XS"

    draft = "off"
    if not low_vram:
        if prefer_mtp and vram >= 16:
            draft = "mtp"
        elif lm_parts and dflash2 and vram >= 16:
            draft = "dflash2"
    return Profile(quantization, vram <= 12, lm_parts, draft)


def _fetch_verified(url: str, sha256: str, destination: Path) -> None:
    import requests

    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=(15, 90)) as response:
        response.raise_for_status()
        with destination.open("wb") as output:
            for data in response.iter_content(chunk_size=1024 * 1024):
                output.write(data)
                digest.update(data)
    if digest.hexdigest() != sha256:
        raise RuntimeError(f"Checksum mismatch for the WanGP runtime component {destination.name}.")


def _extract_source(archive_path: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        for entry in archive.infolist():
            path = PurePosixPath(entry.filename)
            if (
                not path.parts
                or path.parts[0] != SOURCE_DIRNAME
                or ".." in path.parts
                or "\\" in entry.filename
                or ":" in entry.filename
                or stat.S_ISLNK(entry.external_attr >> 16)
            ):
                raise RuntimeError("The WanGP source archive has an invalid path.")
        archive.extractall(destination)


def _install_runtime(runtime: Path, wheel_platform: str, build: tuple[str, str, str]) -> None:
    from filelock import FileLock

    cuda, abi, py_tag = build
    wgp_version = WGP_KERNEL_VERSIONS[cuda]
    runtime.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{runtime}.lock", timeout=900):
        if (
            (runtime / SOURCE_DIRNAME / "LICENSE.txt").is_file()
            and (runtime / "packages" / "wgpkernels").is_dir()
            and (runtime / "packages" / "llamacpp_gguf_cuda").is_dir()
        ):
            return
        wgp_name = f"wgpkernels-{wgp_version}+{cuda}-py3-none-{wheel_platform}.whl"
        gguf_name = f"llamacpp_gguf_cuda-{GGUF_KERNEL_VERSION}+{abi}-{py_tag}-{py_tag}-{wheel_platform}.whl"
        wgp_hash, gguf_hash = WHEEL_HASHES[cuda, wheel_platform]
        with tempfile.TemporaryDirectory(dir=runtime.parent, prefix="qwen4-setup-") as tmp:
            staging = Path(tmp)
            install = staging / "install"
            print("[LLM] Installing isolated WanGP Qwen4 runtime and CUDA kernels.")
            _fetch_verified(SOURCE_URL, SOURCE_SHA256, staging / "source.zip")
            _extract_source(staging / "source.zip", install)
            wheels = staging / wgp_name, staging / gguf_name
            github = "https://github.com/deepbeepmeep"
            _fetch_verified(
                f"{github}/WGPKernels/releases/download/v{wgp_version}/{quote(wgp_name)}",
                wgp_hash, wheels[0],
            )
            _fetch_verified(
                f"{github}/kernels/releases/download/gguf-v{GGUF_KERNEL_VERSION}/{quote(gguf_name)}",
                gguf_hash, wheels[1],
            )
            result = subprocess.run(
                [
                    sys.executable, "-s", "-m", "pip", "--disable-pip-version-check",
                    "install", "--no-index", "--no-deps", "--no-compile",
                    "--target", str(install / "packages"), *(str(path) for path in wheels),
                ],
                capture_output=True, text=True, timeout=300, creationflags=_NO_WINDOW,
            )
            if result.returncode:
                raise RuntimeError(f"Could not install the WanGP Qwen4 kernels: {result.stderr.strip()}")
            install.rename(runtime)


def _probe(source: Path, env: dict[str, str], gpu_index: int) -> dict:
    try:
        result = subprocess.run(
            [sys.executable, "-s", "-c", _PROBE_SCRIPT, str(source), str(gpu_index)],
            env=env, cwd=source.parent, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=180, creationflags=_NO_WINDOW,
        )
    except subprocess.TimeoutExpired as error:
        captured = (error.stderr or error.stdout or b"").decode("utf-8", "replace")
        raise RuntimeError(
            f"WanGP Qwen4 did not finish its CUDA startup checks within 180 seconds.\n{captured[-1500:]}"
        ) from error
    if result.returncode == 0:
        for line in result.stdout.splitlines():
            if line.startswith("MAESTRO_QWEN4 "):
                return json.loads(line.removeprefix("MAESTRO_QWEN4 "))
    details = (result.stderr.strip() or result.stdout.strip())[-1500:]
    raise RuntimeError(f"The isolated WanGP Qwen4 CUDA runtime failed its compatibility check.\n{details}")


def _file_ready(path: Path, expected_bytes: int) -> bool:
    return path.is_file() and path.stat().st_size == expected_bytes


def _ensure_assets(cache_dir: Path, profile: Profile) -> Path:
    assets = cache_dir / MODEL_FOLDER
    missing = [
        name for name in profile.files
        if not _file_ready(assets / name, FILE_SIZES[name])
    ]
    if missing:
        from huggingface_hub import snapshot_download

        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"[LLM] Downloading {profile.quantization} and shared Qwen4 files ({len(missing)} files).")
        snapshot_download(
            MODEL_REPO, revision=MODEL_REVISION, local_dir=cache_dir,
            allow_patterns=[f"{MODEL_FOLDER}/{name}" for name in missing],
            max_workers=3, token=False,
        )
        for name in missing:
            if not _file_ready(assets / name, FILE_SIZES[name]):
                raise RuntimeError(f"The pinned WanGP Qwen4 download is incomplete: {name}.")
    return assets


def prepare(model_id: str, base_cache_dir: str, port: int, *, prefer_mtp: bool = False) -> Launch:
    """Resolve the GPU profile, provision its assets, and return the worker command."""
    import psutil
    import torch

    if not torch.version.cuda or torch.version.hip or not torch.cuda.is_available():
        raise ValueError("WanGP Qwen4 requires a supported NVIDIA CUDA runtime.")
    index = torch.cuda.current_device()
    gpu = torch.cuda.get_device_properties(index)
    if gpu.major < 8 or int(gpu.total_memory / _GIB + 0.5) < 8:
        raise ValueError("WanGP Qwen4 requires an NVIDIA Ampere or newer GPU with at least 8 GB VRAM.")
    wheel_platform = {"win32": "win_amd64", "linux": "linux_x86_64"}.get(sys.platform)
    build = CUDA_BUILDS.get((torch.version.cuda, torch.__version__.split("+")[0], sys.version_info[:2]))
    if not build or not wheel_platform or platform.machine().lower() not in {"x86_64", "amd64"}:
        raise ValueError(
            "WanGP Qwen4 kernels require Maestro's Windows or Linux CUDA 13 / Python 3.11 runtime "
            "(Torch 2.10.0), or CUDA 12.8 / Python 3.10 (Torch 2.7.1)."
        )
    model_cache = Path(base_cache_dir).resolve()
    cuda = build[0]
    wgp_version = WGP_KERNEL_VERSIONS[cuda]
    runtime = model_cache / "bin" / (
        f"qwen4-wangp-{SOURCE_REVISION[:10]}-{wgp_version}-{GGUF_KERNEL_VERSION}-{cuda}-{wheel_platform}"
    )
    _install_runtime(runtime, wheel_platform, build)
    source = runtime / SOURCE_DIRNAME
    env = dict(os.environ)
    env.update(
        PYTHONPATH=str(runtime / "packages"),
        PYTHONNOUSERSITE="1",
        PYTHONUNBUFFERED="1",
        PYTHONUTF8="1",
        HF_HUB_OFFLINE="1",
    )
    # Keep the worker on the pinned component layout even if a WanGP developer
    # override exists in the parent shell.
    env.pop("WGP_QWEN4_SET", None)
    capabilities = _probe(source, env, index)
    legacy_triton = cuda == "cu128"
    if legacy_triton:
        # Maestro's Torch 2.7 build ships Triton 3.3. Use WanGP's eager
        # attention and expert paths on that build. The fused PDL and grouped
        # expert kernels require newer compiler features.
        for key, values in (("WGP_LLM_DISABLE", ("triton", "graphs")), ("WGP_FN_DISABLE", ("hc", "qsa"))):
            existing = filter(None, env.get(key, "").split(","))
            env[key] = ",".join(dict.fromkeys((*existing, *values)))
    elif not capabilities["parts"]:
        # The non-parts recurrent kernel's mutable state is rejected by
        # MMGP graph capture. Keep its eager path and the separate fused kernels.
        disabled = env.get("WGP_LLM_DISABLE", "").split(",")
        env["WGP_LLM_DISABLE"] = ",".join(dict.fromkeys([*filter(None, disabled), "graphs"]))
    profile = select_profile(
        model_id,
        vram_gib=gpu.total_memory / _GIB,
        ram_gib=psutil.virtual_memory().total / _GIB,
        compute_capability=(gpu.major, gpu.minor),
        lm_parts=capabilities["parts"],
        dflash2=capabilities["dflash2"] and not legacy_triton,
        prefer_mtp=prefer_mtp and not legacy_triton,
    )
    assets = _ensure_assets(model_cache / CACHE_FOLDER, profile)
    command = [
        sys.executable, "-s", str(_WORKER),
        "--source-dir", str(source), "--assets-dir", str(assets),
        "--experts-file", EXPERTS[profile.quantization], "--port", str(port),
        "--context", str(CONTEXT_TOKENS), "--draft", profile.draft,
        "--gpu-index", str(index),
    ]
    if legacy_triton:
        command.append("--legacy-triton")
    if profile.fast_cpu_experts:
        command.append("--fast-cpu-experts")
    print(
        f"[LLM] WanGP Qwen4 on {gpu.name}: {profile.quantization}, "
        f"{CONTEXT_TOKENS // 1024}K context, {profile.draft} drafts, "
        f"LM kernels {'on' if profile.lm_parts else 'fallback'}, "
        f"fast CPU experts {'on' if profile.fast_cpu_experts else 'off'}."
    )
    return Launch(command, env, runtime, profile)
