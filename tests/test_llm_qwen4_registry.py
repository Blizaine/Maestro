"""Registry and request contracts for the Maestro Qwen4 local LLM option."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from unittest import mock


_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_APP = os.path.join(_ROOT, "app")
if _APP not in sys.path:
    sys.path.insert(0, _APP)

from services import llm_service


QWEN4_REPO = "kitaniai/Qwen4-35B-A3B-Uncensored-GGUF"
QWEN38_REPO = "JonathanColetti/Qwen3.8-27B-Uncensored-GGUF"
QWEN4_GGUF = "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
QWEN4_REVISION = "4701ec8c1c1ed131546f1d7614e46fdf4d8f3a76"


class TestQwen4Registry(unittest.TestCase):
    def setUp(self):
        self.saved = {
            name: getattr(llm_service, name)
            for name in (
                "_model_id",
                "_provider",
                "_device",
                "_vision_available",
                "_mtp_acceleration",
                "_server_port",
                "_process",
                "_last_generation_metrics",
            )
        }

    def tearDown(self):
        for name, value in self.saved.items():
            setattr(llm_service, name, value)

    def test_model_is_visible_as_a_text_only_local_option(self):
        models = llm_service.get_available_models(provider="local")
        model = next(item for item in models if item["id"] == QWEN4_REPO)

        self.assertEqual(
            model["label"],
            "Qwen4 35B A3B Uncensored (Text, Experimental)",
        )
        self.assertEqual(model["size_hint"], "24 GB VRAM")

    def test_registry_pins_the_gguf_and_starts_with_a_bounded_context(self):
        entry = llm_service.MODEL_REGISTRY[QWEN4_REPO]

        self.assertEqual(entry["gguf_file"], QWEN4_GGUF)
        self.assertEqual(entry["hf_revision"], QWEN4_REVISION)
        self.assertIsNone(entry["mmproj_file"])
        self.assertEqual(entry.get("mmproj_gb", 0), 0)
        self.assertFalse(entry.get("native_vision", False))

        # Keep the initial context and concurrency profile; detailed
        # performance flags may change as the runtime is tuned.
        flags = entry["extra_flags"]
        self.assertEqual(flags[flags.index("-c") + 1], "32768")
        self.assertEqual(flags[flags.index("-np") + 1], "1")

    def test_load_uses_the_isolated_qwen4_runtime_and_skips_projectors(self):
        entry = llm_service.MODEL_REGISTRY[QWEN4_REPO]
        self.assertEqual(entry["llama_min_tag"], "b12973")
        self.assertEqual(entry["llama_runtime_subdir"], "qwen4")

        with tempfile.TemporaryDirectory() as temp_dir:
            model_cache = os.path.join(temp_dir, "models")
            llama_cache = os.path.join(temp_dir, "llama")
            gguf_path = os.path.join(temp_dir, QWEN4_GGUF)
            exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
            expected_runtime_dir = os.path.join(
                os.path.abspath(llama_cache), "qwen4"
            )
            expected_exe = os.path.join(expected_runtime_dir, exe_name)

            process = mock.Mock()
            process.poll.return_value = None
            health = mock.Mock(status_code=200, text='{"status":"ok"}')
            health.json.return_value = {"status": "ok"}

            with (
                mock.patch.dict(os.environ, {"MAESTRO_LLAMA_BIN": llama_cache}),
                mock.patch.multiple(
                    llm_service,
                    _process=None,
                    _model_id="",
                    _provider="local",
                    _device="",
                    _vision_available=False,
                    _mtp_acceleration=False,
                    _server_port=0,
                ),
                mock.patch.object(llm_service, "is_loaded", return_value=False),
                mock.patch.object(
                    llm_service, "_ensure_llama_server"
                ) as ensure_runtime,
                mock.patch.object(
                    llm_service, "get_model_dir", return_value=model_cache
                ),
                mock.patch.object(
                    llm_service, "_download_gguf", return_value=gguf_path
                ) as download,
                mock.patch.object(
                    llm_service, "_resolve_mmproj"
                ) as resolve_mmproj,
                mock.patch.object(
                    llm_service, "_find_free_port", return_value=43125
                ),
                mock.patch.object(
                    llm_service, "_llama_server_env", return_value={}
                ),
                mock.patch.object(
                    llm_service.subprocess, "Popen", return_value=process
                ) as popen,
                mock.patch.object(llm_service, "_start_log_reader"),
                mock.patch.object(
                    llm_service.requests, "get", return_value=health
                ),
                mock.patch.object(llm_service.os.path, "getsize", return_value=2_000_000_000),
                mock.patch.object(llm_service.time, "sleep"),
            ):
                llm_service.load_model(
                    model_id=QWEN4_REPO,
                    device="cpu",
                    provider="local",
                )

                ensure_runtime.assert_called_once_with(
                    expected_runtime_dir,
                    device="cpu",
                    minimum_tag="b12973",
                )
                download.assert_called_once_with(
                    QWEN4_REPO,
                    QWEN4_GGUF,
                    mock.ANY,
                    revision=QWEN4_REVISION,
                )
                resolve_mmproj.assert_not_called()
                self.assertFalse(llm_service._vision_available)

                command = popen.call_args.args[0]
                self.assertEqual(command[0], expected_exe)
                self.assertNotIn("--mmproj", command)

    def test_writer_default_stays_nonthinking_and_creative_requests_can_think(self):
        self.assertEqual(
            llm_service.DEFAULT_HF_REPO,
            "Abhiray/gemma-4-E4B-it-heretic-GGUF",
        )
        with mock.patch.multiple(
            llm_service, _model_id=QWEN4_REPO, _provider="local"
        ):
            system, enabled, budget = llm_service._prepare_thinking(
                "Write a scene.", None, 0
            )
            self.assertEqual(system, "Write a scene.")
            self.assertIs(enabled, False)
            self.assertEqual(budget, 0)

            _, enabled, budget = llm_service._prepare_thinking(
                "Write a scene.", True, 0
            )
            self.assertIs(enabled, True)
            self.assertGreater(budget, 0)

            with mock.patch.object(
                llm_service,
                "generate",
                return_value="A vivid cinematic scene.",
            ) as generate:
                result = llm_service.enhance_prompt(
                    "A traveler enters an impossible city.",
                    mode="video",
                )

            self.assertEqual(result, "A vivid cinematic scene.")
            args = generate.call_args.kwargs
            self.assertIs(args["enable_thinking"], True)
            self.assertGreater(args["thinking_budget"], 0)

    def test_qwen4_effort_defaults_and_medium_alias_leave_other_qwen_unchanged(self):
        with mock.patch.multiple(
            llm_service, _model_id=QWEN4_REPO, _provider="local"
        ):
            entry = llm_service.MODEL_REGISTRY[QWEN4_REPO]
            self.assertEqual(entry["default_reasoning_effort"], "low")

            default_payload = {}
            effort = llm_service._apply_reasoning_controls(
                default_payload,
                enable_thinking=True,
                thinking_budget=1024,
            )
            self.assertEqual(effort, "low")
            self.assertEqual(default_payload["reasoning_effort"], "low")
            self.assertEqual(default_payload["thinking_budget_tokens"], 1024)
            self.assertEqual(
                default_payload["chat_template_kwargs"],
                {"enable_thinking": True, "reasoning_effort": "low"},
            )

            medium_payload = {}
            effort = llm_service._apply_reasoning_controls(
                medium_payload,
                enable_thinking=True,
                thinking_budget=512,
                reasoning_effort="medium",
            )
            self.assertEqual(effort, "high")
            self.assertEqual(medium_payload["reasoning_effort"], "high")
            self.assertEqual(
                medium_payload["chat_template_kwargs"]["reasoning_effort"],
                "high",
            )
            self.assertEqual(medium_payload["thinking_budget_tokens"], 512)

        with mock.patch.multiple(
            llm_service, _model_id=QWEN38_REPO, _provider="local"
        ):
            qwen38_payload = {}
            effort = llm_service._apply_reasoning_controls(
                qwen38_payload,
                enable_thinking=True,
                thinking_budget=16384,
                reasoning_effort="xhigh",
            )

        self.assertEqual(effort, "xhigh")
        self.assertEqual(qwen38_payload["reasoning_effort"], "xhigh")
        self.assertEqual(
            qwen38_payload["chat_template_kwargs"]["reasoning_effort"],
            "xhigh",
        )

    def test_json_schema_route_forces_thinking_and_effort_off(self):
        llm_service._model_id = QWEN4_REPO
        llm_service._provider = "local"
        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "choices": [
                {"finish_reason": "stop", "message": {"content": '{"ok":true}'}}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3},
        }

        with (
            mock.patch(
                "services.studio_enhancement.check_cancelled"
            ),
            mock.patch(
                "services.studio_enhancement.is_cancellable",
                return_value=False,
            ),
            mock.patch.object(llm_service, "is_loaded", return_value=True),
            mock.patch.object(llm_service, "_cancel_idle_timer"),
            mock.patch.object(llm_service, "_reset_idle_timer"),
            mock.patch.object(
                llm_service.requests, "post", return_value=response
            ) as post,
        ):
            result = llm_service.generate(
                "Return a JSON object.",
                max_new_tokens=64,
                enable_thinking=True,
                thinking_budget=4096,
                reasoning_effort="medium",
                json_schema={"type": "object"},
            )

        self.assertEqual(result, '{"ok":true}')
        sent = post.call_args.kwargs["json"]
        self.assertEqual(
            sent["response_format"],
            {"type": "json_object", "schema": {"type": "object"}},
        )
        self.assertEqual(sent["max_tokens"], 64)
        self.assertIs(sent["enable_thinking"], False)
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False})
        self.assertNotIn("reasoning_effort", sent)
        self.assertNotIn("thinking_budget_tokens", sent)


if __name__ == "__main__":
    unittest.main(verbosity=2)
