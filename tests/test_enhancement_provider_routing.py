"""Enhancement routing respects checkpoint architecture and provider settings."""
import ast
import asyncio
import os
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))


class TestEnhancementProviderRouting(unittest.TestCase):
    def setUp(self):
        # Functions extracted from launch.py supply their own app namespace;
        # lazy guide imports also need an isolated model metadata registry.
        registry = patch.dict(sys.modules, {"wgp": SimpleNamespace(get_model_def=lambda _: {})})
        registry.start()
        self.addCleanup(registry.stop)

    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "app/launch.py"
        nodes = [n for n in ast.parse(path.read_text(encoding="utf-8")).body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and n.name in {"_ensure_llm_loaded", "_llm_enhance_prompt_payload", "_active_lora_hint", "_enhance_with_wangp"}]
        for node in nodes:
            node.decorator_list = []
        cls.code = compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec")

    def test_speech_writer_controls_reach_native_writer_even_with_legacy_enhancer_enabled(self):
        from services import llm_service

        namespace = {
            "wgp": SimpleNamespace(server_config={"enhancer_enabled": 1, "services": {}},
                                   get_model_def=lambda _: {}),
            "enhancement_settings": lambda settings: settings,
            "enhancement_warnings": lambda: [],
            "_PUBLIC_LLM_PROVIDERS": {"openai", "anthropic"},
        }
        exec(self.code, namespace)
        legacy = AsyncMock(return_value={"enhanced": "Wrong cinematic path"})
        namespace.update(_ensure_llm_loaded=Mock(), _active_lora_hint=lambda *args: "",
                         _enhance_with_wangp=legacy)
        with patch.object(llm_service, "enhance_prompt", return_value="Speaker 1: Hello.") as writer:
            result = asyncio.run(namespace["_llm_enhance_prompt_payload"]({
                "prompt": "A lighthouse story.", "mode": "audio", "model_type": "fish_drama3_int4",
                "tts_enhance_mode": "monologue", "tts_voice_count": 1,
                "tts_writer_instructions": "A warm narrator", "tts_target_minutes": 12,
            }))
        legacy.assert_not_called()
        self.assertEqual(result["enhanced"], "Speaker 1: Hello.")
        self.assertEqual(writer.call_args.kwargs["tts_writer_instructions"], "A warm narrator")
        self.assertEqual(writer.call_args.kwargs["tts_target_minutes"], 12)
        self.assertEqual(writer.call_args.kwargs["max_new_tokens"], 2048)

    def test_single_clip_video_routing_uses_registered_architecture(self):
        from services import llm_service
        from services.enhance_guides import get_enhance_guide
        # Import native dependencies before patch.dict restores sys.modules.
        from models.minimax_h3 import reference_handoff  # noqa: F401

        pruned = "minimax_h3_ref2va"
        imported = "synthetic_import_references"
        frames = "minimax_h3"
        imported_frames = "synthetic_import_frames"
        unrelated = "wan2_2_t2v"
        models = {
            pruned: {"architecture": "minimax_h3_ref2va", "omni_reference": True},
            imported: {"architecture": "minimax_h3_ref2va", "omni_reference": True},
            frames: {"architecture": "minimax_h3"},
            imported_frames: {"architecture": "minimax_h3"},
            unrelated: {"architecture": "wan2_2_t2v"},
        }
        references = [{"type": "image", "path": "synthetic-luma.png", "role": "Luma"}]
        repeated_action = "The small indicator flickers steadily. " * 3
        ref2va_draft = (
            "subject_definitions: <Subject 1> is Luma from <Picture 1>.\n"
            "summary: [Reference to Video] Luma checks a meter.\n"
            "retention_analysis: <Picture 1>: fully_preserved.\n"
            f"detailed_description: [Shot 1] {repeated_action} Luma checks the meter.\n"
            "overall_soundscape: Quiet ventilation.\n"
            "non_diegetic_music: N/A"
        )
        frames_draft = (
            "integrated_multimodal_description: [Shot 1] Luma checks the meter.\n"
            "overall_soundscape: Quiet ventilation.\n"
            "non_diegetic_music: N/A"
        )
        sections = ["subject_definitions", "summary", "retention_analysis",
                    "detailed_description", "overall_soundscape", "non_diegetic_music"]

        for model_id, budget in ((pruned, 1200), (imported, 1200), (frames, 1280),
                                 (imported_frames, 1280), (unrelated, 512)):
            for legacy_enabled in (0, 1):
                with self.subTest(model_id=model_id, legacy_enabled=legacy_enabled):
                    registry = SimpleNamespace(
                        get_model_def=models.get,
                        server_config={"enhancer_enabled": legacy_enabled, "services": {}},
                    )
                    namespace = {"wgp": registry, "enhancement_settings": dict,
                                 "enhancement_warnings": lambda: [], "_PUBLIC_LLM_PROVIDERS": set()}
                    exec(self.code, namespace)
                    legacy = AsyncMock(return_value={"enhanced": "Legacy writer response"})
                    namespace.update(_ensure_llm_loaded=Mock(), _active_lora_hint=lambda *_: "",
                                     _enhance_with_wangp=legacy)
                    omni = model_id in (pruned, imported)
                    draft = ref2va_draft if omni else frames_draft
                    with (
                        patch.dict(sys.modules, {"wgp": registry}),
                        patch.object(llm_service, "generate", return_value=draft) as writer,
                        patch.object(llm_service, "_clean_enhance_output",
                                     wraps=llm_service._clean_enhance_output) as cleanup,
                        patch("services.enhance_guides.get_enhance_guide", wraps=get_enhance_guide) as guide,
                    ):
                        result = asyncio.run(namespace["_llm_enhance_prompt_payload"]({
                            "prompt": "Luma silently checks the meter.", "mode": "video",
                            "model_type": model_id, "duration_seconds": 14.4,
                            "minimax_h3_references": references, "image_paths": ["browser-placeholder.png"],
                            "reference_context": "Browser-only inventory marker.",
                        }))
                    if model_id == unrelated and legacy_enabled:
                        self.assertEqual(result["enhanced"], "Legacy writer response")
                        legacy.assert_awaited_once()
                        writer.assert_not_called()
                        continue
                    legacy.assert_not_called()
                    guide.assert_called_once()
                    self.assertEqual(guide.call_args.args[0], model_id)
                    writer.assert_called()
                    request = writer.call_args_list[0].kwargs
                    self.assertEqual(request["max_new_tokens"], budget)
                    self.assertEqual(cleanup.call_args.kwargs["preserve_structure"], model_id != unrelated)
                    system = request["system_prompt"]
                    self.assertEqual("CRITICAL MINIMAX H3 REF2VA OUTPUT CONTRACT" in system, omni)
                    self.assertEqual("CRITICAL MINIMAX H3 OUTPUT CONTRACT" in system,
                                     model_id in (frames, imported_frames))
                    self.assertEqual(request["image_paths"], ["synthetic-luma.png"] if omni
                                     else ["browser-placeholder.png"])
                    self.assertEqual("Browser-only inventory marker." in request["prompt"], not omni)
                    if omni:
                        writer.assert_called_once()
                        self.assertIn("<Subject 1> is Luma from <Picture 1>", request["prompt"])
                        self.assertEqual(re.findall(r"^(\w+):", result["enhanced"], re.MULTILINE), sections)
                        self.assertIn(repeated_action.strip(), result["enhanced"])

    def test_speech_writer_receives_selected_duration_without_an_override(self):
        from services import llm_service

        namespace = {
            "wgp": SimpleNamespace(server_config={"enhancer_enabled": 0, "services": {}},
                                   get_model_def=lambda _: {}),
            "enhancement_settings": lambda settings: settings,
            "enhancement_warnings": lambda: [],
            "_PUBLIC_LLM_PROVIDERS": {"openai", "anthropic"},
        }
        exec(self.code, namespace)
        namespace.update(_ensure_llm_loaded=Mock(), _active_lora_hint=lambda *args: "")
        with patch.object(llm_service, "enhance_prompt", return_value="A lighthouse story.") as writer:
            asyncio.run(namespace["_llm_enhance_prompt_payload"]({
                "prompt": "Tell a story about a lighthouse.", "mode": "audio",
                "model_type": "fish_drama3_int4", "tts_enhance_mode": "monologue",
                "duration_seconds": 1200, "tts_target_minutes": 0, "max_new_tokens": 1600,
            }))
        self.assertEqual(writer.call_args.kwargs["duration_seconds"], 1200)
        self.assertEqual(writer.call_args.kwargs["tts_target_minutes"], 0)
        self.assertEqual(writer.call_args.kwargs["max_new_tokens"], 1600)

    def test_flux3_uses_native_guide_when_legacy_cinematic_enhancer_is_enabled(self):
        from services import llm_service

        namespace = {
            "wgp": SimpleNamespace(server_config={"enhancer_enabled": 1, "services": {}},
                                   get_model_def=lambda _: {}),
            "enhancement_settings": lambda settings: settings,
            "enhancement_warnings": lambda: [],
            "_PUBLIC_LLM_PROVIDERS": {"openai", "anthropic"},
        }
        exec(self.code, namespace)
        loader = Mock()
        legacy = AsyncMock(return_value={"enhanced": "Legacy draft"})
        namespace.update(_ensure_llm_loaded=loader, _active_lora_hint=lambda *args: "",
                         _enhance_with_wangp=legacy)
        with patch.object(llm_service, 'enhance_prompt', return_value='Native caption') as writer:
            result = asyncio.run(namespace['_llm_enhance_prompt_payload']({
                'prompt': 'A woodcut fox.', 'mode': 'image', 'model_type': 'flux3_klein',
                'image_paths': ['first.png', 'second.png'],
            }))
        self.assertEqual(result['enhanced'], 'Native caption')
        self.assertEqual(writer.call_args.kwargs['model_type'], 'flux3_klein')
        self.assertEqual(writer.call_args.kwargs['image_paths'], ['first.png', 'second.png'])
        loader.assert_called_once_with()
        legacy.assert_not_called()

        loader.reset_mock()
        result = asyncio.run(namespace['_llm_enhance_prompt_payload']({
            'prompt': 'A woodcut fox.', 'mode': 'image', 'model_type': 'flux2_klein_9b',
        }))
        self.assertEqual(result['enhanced'], 'Legacy draft')
        legacy.assert_awaited_once()
        self.assertEqual(legacy.call_args.kwargs["model_type"], "flux2_klein_9b")
        loader.assert_not_called()

    def test_wangp_writer_gets_the_same_native_reference_guide(self):
        from services.enhance_guides import get_enhance_guide

        runtime = SimpleNamespace(
            enhancer_offloadobj=Mock(),
            prompt_enhancer_image_caption_model=None,
            prompt_enhancer_image_caption_processor=None,
            prompt_enhancer_llm_model=object(),
            prompt_enhancer_llm_tokenizer=None,
            server_config={},
        )
        namespace = {"wgp": runtime, "asyncio": asyncio, "os": os}
        exec(self.code, namespace)
        writer = Mock(return_value=["Preserve the woodcut and make the sky deeper blue."])
        prompt_utils = SimpleNamespace(
            generate_cinematic_prompt=writer,
            T2V_CINEMATIC_PROMPT="", T2I_VISUAL_PROMPT="", IT2V_CINEMATIC_PROMPT="", IT2I_VISUAL_PROMPT="",
        )
        reference_image = object()
        with patch.dict(sys.modules, {
            "PIL": SimpleNamespace(Image=SimpleNamespace(open=Mock(return_value=reference_image))),
            "mmgp": SimpleNamespace(offload=None),
            "shared.prompt_enhancer.prompt_enhance_utils": prompt_utils,
        }):
            result = asyncio.run(namespace["_enhance_with_wangp"](
                "Make the sky deeper blue.", "image", 1, model_type="flux2_klein_9b",
                image_paths=[__file__], reference_context="The reference supplies the composition.",
            ))
        assert "FLUX.2 KLEIN 9B IMAGE-EDIT PROMPT GUIDE" in writer.call_args.kwargs["prompt_enhancer_instructions"]
        assert get_enhance_guide("flux2_klein_9b", "image", has_images=True) in writer.call_args.kwargs["prompt_enhancer_instructions"]
        assert "The reference supplies the composition." in writer.call_args.args[4][0]
        assert writer.call_args.args[5] == [reference_image]
        assert result["enhanced"] == "Preserve the woodcut and make the sky deeper blue."

    def test_override_keeps_each_remote_provider_and_its_key(self):
        from services import llm_service

        for provider in ("remote", "openai", "anthropic"):
            with self.subTest(provider=provider):
                config = {"llm_provider": provider, "llm_model_id": "director-model",
                          "llm_remote_url": "http://localhost:1234/v1", "llm_device": "cpu"}
                loader = Mock()
                service = SimpleNamespace(
                    load_model=loader, provider_api_key=lambda p, s: f"key-for-{p}",
                    provider_base_url=llm_service.provider_base_url,
                )
                package = ModuleType("services")
                package.llm_service = service
                namespace = {"wgp": SimpleNamespace(server_config={"services": config}),
                             "enhancement_settings": lambda s: dict(s), "_DEFAULT_LLM_REPO": "default",
                             "_llm_default_device": lambda: "cpu"}
                exec(self.code, namespace)
                with patch.dict(sys.modules, {"services": package}):
                    namespace["_ensure_llm_loaded"](model_id="writer:27b", device="cuda")
                url = "" if provider == "anthropic" else config["llm_remote_url"]
                loader.assert_called_once_with(model_id="writer:27b", device="cuda", provider=provider,
                                               remote_url=url, api_key=f"key-for-{provider}",
                                               mtp_acceleration=False)

    def test_queue_snapshot_and_local_defaults_are_respected(self):
        from services import llm_service

        loader = Mock()
        service = SimpleNamespace(
            load_model=loader, provider_api_key=lambda p, s: "",
            provider_model_id=llm_service.provider_model_id,
            provider_base_url=llm_service.provider_base_url,
        )
        package = ModuleType("services")
        package.llm_service = service
        snapshot = {"llm_model_id": "queued-local-model", "llm_device": "cpu", "llm_provider": "local"}
        namespace = {"wgp": SimpleNamespace(server_config={"services": {"llm_model_id": "changed-model"}}),
                     "enhancement_settings": lambda s: snapshot, "_DEFAULT_LLM_REPO": "default",
                     "_llm_default_device": lambda: "cuda"}
        exec(self.code, namespace)
        with patch.dict(sys.modules, {"services": package}):
            namespace["_ensure_llm_loaded"]()
        loader.assert_called_once_with(model_id="queued-local-model", device="cpu", provider="local",
                                       remote_url="", api_key="", mtp_acceleration=False)

    def test_enhance_endpoint_keeps_remote_override_and_skips_local_dedicated_model(self):
        from services import llm_service

        class ReachedModelSelection(Exception):
            pass

        for provider in ("remote", "openai", "anthropic"):
            with self.subTest(provider=provider):
                config = {"llm_provider": provider, "llm_model_id": "director-model",
                          "enhance_llm_model_id": "remote-writer", "enhance_llm_device": "cpu",
                          "llm_remote_url": "http://localhost:1234/v1",
                          "llm_remote_api_key": "remote-key", "openai_api_key": "openai-key",
                          "anthropic_api_key": "anthropic-key"}
                lookup = Mock(return_value={"prompt_enhancer_model": "local/dedicated-writer"})
                namespace = {"wgp": SimpleNamespace(server_config={"services": config}, get_model_def=lookup),
                             "enhancement_settings": lambda settings: settings,
                             "_PUBLIC_LLM_PROVIDERS": {"openai", "anthropic"},
                             "_DEFAULT_LLM_REPO": "default", "_llm_default_device": lambda: "cuda"}
                exec(self.code, namespace)
                with patch.object(llm_service, "load_model", side_effect=ReachedModelSelection) as loader:
                    with self.assertRaises(ReachedModelSelection):
                        asyncio.run(namespace["_llm_enhance_prompt_payload"]({
                            "prompt": "Describe a rainy street", "mode": "image", "model_type": "image-model",
                        }))
                lookup.assert_not_called()
                url = "" if provider == "anthropic" else config["llm_remote_url"]
                loader.assert_called_once_with(model_id="remote-writer", device="cpu", provider=provider,
                                               remote_url=url, api_key=f"{provider}-key",
                                               mtp_acceleration=False)


if __name__ == "__main__":
    unittest.main()
