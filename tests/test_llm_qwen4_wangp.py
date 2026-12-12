"""WanGP Qwen4 profile selection and local writer lifecycle."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

_APP = Path(__file__).resolve().parents[1] / "app"
if str(_APP) not in sys.path:
    sys.path.insert(0, str(_APP))

from services import llm_service, qwen4_wangp as qwen4
from services.qwen4_wangp_worker import _omit_disabled_triton_pdl


class TestWanGPQwen4(unittest.TestCase):
    def test_profile_routes_by_hardware_and_memory(self):
        for vram in (7.99, 11.99):
            with self.subTest(vram=vram):
                low = qwen4.select_profile(
                    qwen4.LOW_VRAM_ID, vram_gib=vram, ram_gib=32,
                    compute_capability=(8, 6), lm_parts=False, dflash2=True,
                )
                self.assertEqual(low.quantization, "IQ2_XS")
                self.assertTrue(low.fast_cpu_experts)
                self.assertEqual(low.draft, "off")
                self.assertIn(qwen4.DENSE_GGUF[0], low.files)
                self.assertTrue(set(qwen4.MTP_FILES).issubset(low.files))
                self.assertEqual(low.files.count(qwen4.MTP_FILES[1]), 1)
                self.assertNotIn(qwen4.DFLASH2_FILES[1], low.files)

        auto = qwen4.select_profile(
            qwen4.AUTO_ID, vram_gib=11.99, ram_gib=24,
            compute_capability=(8, 6), lm_parts=False, dflash2=False,
        )
        self.assertEqual(auto.quantization, "IQ2_XS")

        for compute, expected in (((8, 9), "IQ4_XS"), ((12, 0), "NVFP4")):
            with self.subTest(compute=compute):
                auto = qwen4.select_profile(
                    qwen4.AUTO_ID, vram_gib=23.99, ram_gib=32,
                    compute_capability=compute, lm_parts=True, dflash2=True,
                )
                self.assertEqual(auto.quantization, expected)
                self.assertEqual(auto.draft, "dflash2")
                self.assertIn(qwen4.DFLASH2_FP8, auto.files)
                self.assertTrue(set(qwen4.MTP_FILES).issubset(auto.files))

    def test_native_fp4_requires_kernels_and_mtp_is_explicit(self):
        auto = qwen4.select_profile(
            qwen4.AUTO_ID, vram_gib=24, ram_gib=32,
            compute_capability=(12, 0), lm_parts=False, dflash2=True,
            prefer_mtp=True,
        )
        self.assertEqual(auto.quantization, "IQ4_XS")
        self.assertEqual(auto.draft, "mtp")
        self.assertEqual(auto.files.count(qwen4.MTP_FILES[1]), 1)

    def test_runtime_downloads_the_source_and_kernels_for_each_cuda_build(self):
        cases = (
            (("13.0", "2.10.0", (3, 11)), "1.7.0"),
            (("12.8", "2.7.1", (3, 10)), "1.6.0"),
        )
        for runtime_versions, kernel_version in cases:
            cuda_build = qwen4.CUDA_BUILDS[runtime_versions]
            cuda, abi, python_tag = cuda_build
            for wheel_platform in ("win_amd64", "linux_x86_64"):
                with (
                    self.subTest(cuda=cuda, platform=wheel_platform),
                    TemporaryDirectory() as temporary,
                    patch.object(qwen4, "_fetch_verified") as fetch,
                    patch.object(qwen4, "_extract_source", side_effect=lambda _archive, path: path.mkdir()),
                    patch.object(qwen4.subprocess, "run", return_value=Mock(returncode=0)),
                ):
                    qwen4._install_runtime(Path(temporary) / "runtime", wheel_platform, cuda_build)
                    self.assertEqual(len(fetch.call_args_list), 3)
                    self.assertEqual(fetch.call_args_list[0].args[:2], (qwen4.SOURCE_URL, qwen4.SOURCE_SHA256))
                    self.assertEqual(
                        fetch.call_args_list[1].args[0],
                        f"https://github.com/deepbeepmeep/WGPKernels/releases/download/v{kernel_version}/"
                        f"wgpkernels-{kernel_version}%2B{cuda}-py3-none-{wheel_platform}.whl",
                    )
                    self.assertTrue(fetch.call_args_list[2].args[0].endswith(
                        f"/gguf-v1.0.34/llamacpp_gguf_cuda-1.0.34%2B{abi}-{python_tag}-{python_tag}-{wheel_platform}.whl"
                    ))

    def test_legacy_triton_keeps_non_pdl_launches_compatible(self):
        launch = Mock(return_value="result")
        get_launch = Mock(return_value=launch)
        kernel = object()
        grid = (3,)
        compatible_launch = _omit_disabled_triton_pdl(get_launch)(kernel, grid)

        assert compatible_launch("tensor", PDL=False, launch_pdl=False) == "result"
        get_launch.assert_called_once_with(kernel, grid)
        launch.assert_called_once_with("tensor", PDL=False)
        compatible_launch("tensor", PDL=True, launch_pdl=True)
        launch.assert_called_with("tensor", PDL=True, launch_pdl=True)

    def test_catalog_keeps_both_runtimes_and_cuda_profiles_in_the_same_picker(self):
        catalog = {row["id"]: row for row in llm_service.get_available_models()}
        self.assertIn("kitaniai/Qwen4-35B-A3B-Uncensored-GGUF", catalog)
        for model_id in qwen4.MODEL_IDS:
            self.assertTrue(catalog[model_id]["cuda_only"])
            self.assertEqual(llm_service.local_model_device(model_id, "cpu"), "cuda")

    def test_wangp_start_reuses_same_writer_and_reports_actual_draft_mode(self):
        profile = qwen4.Profile("IQ4_XS", False, True, "dflash2")
        launch = qwen4.Launch(["python", "worker.py"], {}, _APP, profile)
        process = Mock()
        process.poll.return_value = None
        health = Mock(status_code=200, text='{"status":"ok"}')
        health.json.return_value = {"status": "ok"}
        with (
            patch.multiple(
                llm_service, _process=None, _model_id="", _device="", _provider="local",
                _mtp_acceleration=False, _runtime_details={}, _server_port=0,
                _vision_available=False, _remote_url="", _api_key="",
            ),
            patch.object(qwen4, "prepare", return_value=launch) as prepare,
            patch.object(llm_service, "_get_server_exe") as llama_server,
            patch.object(llm_service, "get_model_dir", return_value="model-cache"),
            patch.object(llm_service, "_find_free_port", return_value=43123),
            patch.object(llm_service.subprocess, "Popen", return_value=process),
            patch.object(llm_service, "_start_log_reader"),
            patch.object(llm_service.requests, "get", return_value=health),
        ):
            llm_service.load_model(qwen4.AUTO_ID)
            llm_service.load_model(qwen4.AUTO_ID)
            prepare.assert_called_once_with(qwen4.AUTO_ID, "model-cache", 43123, prefer_mtp=False)
            llama_server.assert_not_called()
            status = llm_service.get_status()
            self.assertEqual(status["device"], "cuda")
            self.assertEqual(status["runtime"], "wangp")
            self.assertEqual(status["speculative_decoding"], "dflash2")
            self.assertEqual(status["context_tokens"], 65536)
            self.assertFalse(status["mtp_acceleration"])
            llm_service.unload_model()
            process.terminate.assert_called_once()
            self.assertNotIn("runtime", llm_service.get_status())
