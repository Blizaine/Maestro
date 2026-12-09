"""WanGP Qwen4 profile selection and local writer lifecycle."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

_APP = Path(__file__).resolve().parents[1] / "app"
if str(_APP) not in sys.path:
    sys.path.insert(0, str(_APP))

from services import llm_service, qwen4_wangp as qwen4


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
                self.assertNotIn(qwen4.MTP_FILES[0], auto.files)

    def test_native_fp4_requires_kernels_and_mtp_is_explicit(self):
        auto = qwen4.select_profile(
            qwen4.AUTO_ID, vram_gib=24, ram_gib=32,
            compute_capability=(12, 0), lm_parts=False, dflash2=True,
            prefer_mtp=True,
        )
        self.assertEqual(auto.quantization, "IQ4_XS")
        self.assertEqual(auto.draft, "mtp")
        self.assertEqual(auto.files.count(qwen4.MTP_FILES[1]), 1)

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
