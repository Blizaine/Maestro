"""Exercise the native routes and failure boundaries without importing the GPU server."""
import ast
import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
from services import krea_identity_capabilities as identity
from services.generation_memory import cleanup_failed_generation
from test_krea_identity_capabilities import tensor, write_index


def functions(file, *names):
    tree = ast.parse((APP / file).read_text(encoding="utf8"))
    return [n for n in tree.body if getattr(n, "name", None) in names]


def execute(nodes, scope):
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.Module(nodes, type_ignores=[]), "backend", "exec"), scope)


class IdentityRouting(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root / "imported.safetensors"
        self.vision = self.root / "vision"
        self.vision.touch()
        self.variant = identity.discover_variants({"opaque": {"architecture": "krea2_turbo"}})["opaque"][1]
        self.id = self.variant["variant_id"]
        self.adapter = self.root / identity.ADAPTERS["v2_r128"]
        write_index(self.base, {"first.weight": tensor([6144, 64]),
                                "blocks.0.attn.wk.weight": tensor([1536, 6144]),
                                "blocks.0.attn.wq.weight": tensor([6144, 6144])})
        target = "diffusion_model.blocks.0.attn.wq.lora_"
        write_index(self.adapter, {target + "A.weight": tensor([1, 6144]),
                                   target + "B.weight": tensor([6144, 1])})
        self.definition = identity.build_edit_definition(
            self.variant, {"architecture": "krea2_turbo", "auto_quantize": True},
            {"vision_encoder_filename": "vision"}, {}, ["bundled"], [0.3])
        self.registry = {self.id: self.definition, "opaque": {"architecture": "krea2_turbo"}}
        self.scope = dict(get_model_def=self.registry.get, args=SimpleNamespace(save_quantized=False),
                          get_model_filename=lambda *args: self.base.name,
                          get_compatible_local_model_filename=lambda *args: self.base,
                          transformer_quantization="int8", transformer_dtype_policy="",
                          fl=SimpleNamespace(locate_file=lambda *a, **kw: self.vision),
                          resolve_lora_path=lambda model, name: self.root / name)
        execute(functions("wgp.py", "identity_selection"), self.scope)
        self.select = self.scope["identity_selection"]

    def test_download_and_civitai_ownership(self):
        from services.civitai_catalog import model_accepts_adapter
        self.assertTrue(model_accepts_adapter(self.id, self.definition, "Krea 2 Turbo"))
        self.assertFalse(model_accepts_adapter(self.id, self.definition, "SDXL"))
        engine = Mock()
        engine.get_model_def.return_value = self.definition
        scope = {"wgp": engine, "JSONResponse": lambda body, status_code: status_code}
        execute(functions("launch.py", "download_model"), scope)
        self.assertEqual(scope["download_model"](self.id), 409)

    def test_portable_distinct_ids_and_explicit_definition_collision(self):
        sources = ["CON", "a:b", "a/b", "A:B", "x" * 1000]
        ids = {identity.variant_id(source, "v1_2") for source in sources}
        self.assertEqual(len(ids), len(sources))
        for value in ids:
            self.assertRegex(value, r"^krea_identity_[a-f0-9]{32}$")
        descriptors = identity.discover_variants({"opaque": self.registry["opaque"], self.id.upper(): {}})
        self.assertEqual([v["adapter_version"] for v in descriptors["opaque"]], ["v1_2", "v2_full"])

    def test_registry_routes_source_through_edit_handler_and_removes_obsolete_variants(self):
        import glob
        from unittest.mock import patch
        from types import SimpleNamespace

        def family(base, definition):
            return {"vision_encoder_filename": "vision"} if base.endswith("_edit") else {}

        scope = dict(glob=glob, os=os, json=json, models_def={}, model_types={},
                     model_types_handlers={k: SimpleNamespace(query_model_def=family)
                                           for k in ("krea2_turbo", "krea2_turbo_edit")})
        execute(functions("wgp.py", "load_model_definitions", "init_model_def", "get_model_def",
                          "get_model_recursive_prop", "get_base_model_type"), scope)
        source = self.root / "opaque.json"
        source.write_text(json.dumps({"model": dict(architecture="krea2_turbo", URLs=["local"],
                                                     auto_quantize=True)}))
        template = APP / "defaults/krea2_turbo_edit.json"
        files = [str(template), str(source)]
        with patch.object(glob, "glob", side_effect=lambda pattern: files.copy() if "defaults" in pattern else []):
            scope["load_model_definitions"]()
            definition = scope["models_def"][self.id]
            self.assertEqual(definition["URLs"], "opaque")
            self.assertEqual(scope["get_model_recursive_prop"](self.id, "URLs"), ["local"])
            self.assertTrue(definition["auto_quantize"])
            self.assertEqual(definition["vision_encoder_filename"], "vision")
            self.assertNotIn(self.id, scope["displayed_model_types"])
            self.assertEqual(definition["settings"]["custom_settings"]["krea2_ref_boost"], 1.0)
            self.assertNotIn("loras", scope["models_def"]["opaque"])
            files.remove(str(source))
            scope["load_model_definitions"]()
            self.assertNotIn(self.id, scope["models_def"])

    def test_effective_definition_and_queue_roundtrip(self):
        self.assertEqual(self.definition["architecture"], "krea2_turbo_edit")
        self.assertTrue(self.definition["auto_quantize"])
        self.assertEqual(self.definition["URLs"], "opaque")
        self.assertEqual(self.definition["loras_multipliers"], [0.3, 1])
        self.assertEqual(self.definition["loras"], ["bundled", self.adapter.name])
        scope = {"wgp": SimpleNamespace(identity_selection=self.select)}
        execute(functions("launch.py", "_capture_identity_selection"), scope)
        body = {"model_type": self.id, "activated_loras": ["personal"], "loras_multipliers": "0.4"}
        scope["_capture_identity_selection"](body)
        frozen = json.loads(json.dumps(body))
        scope["_capture_identity_selection"](frozen)
        self.assertEqual(frozen, body)
        stamp = frozen["_krea_identity_selection"]
        self.scope["transformer_dtype_policy"] = "fp16"
        with self.assertRaisesRegex(ValueError, "changed"):
            self.select(self.id, [], stamp)
        self.scope["transformer_dtype_policy"] = ""
        self.definition["auto_quantize"] = False
        with self.assertRaisesRegex(ValueError, "changed"):
            self.select(self.id, [], stamp)
        del self.registry[self.id]
        with self.assertRaisesRegex(ValueError, "no longer available"):
            self.select(self.id, [], stamp)

    def test_missing_inputs_replaced_files_and_incompatible_rank(self):
        stamp = self.select(self.id, [])
        self.vision.unlink()
        with self.assertRaisesRegex(ValueError, "vision_encoder"):
            self.select(self.id, [], stamp)
        self.vision.write_bytes(b"replacement")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.select(self.id, [], stamp)
        write_index(self.adapter, {"diffusion_model.blocks.0.attn.wq.lora_A.weight": tensor([1, 2])})
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.select(self.id, [])
        self.adapter.unlink()
        with self.assertRaisesRegex(ValueError, "adapter"):
            self.select(self.id, [])
        self.assertIsNone(self.select("opaque", []))

    def test_conflicts_include_links_copies_and_other_version(self):
        os.link(self.adapter, self.root / "linked")
        (self.root / "copy").write_bytes(self.adapter.read_bytes())
        for name in ["linked", "copy", self.adapter.name, identity.ADAPTERS["v1_2"], identity.ADAPTERS["v2_full"]]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "owns its adapter"):
                self.select(self.id, [name])
        with self.assertRaisesRegex(ValueError, "absent"):
            identity.validate_adapter_stack([], [self.adapter], self.adapter)

    def test_shared_asset_delete_rejected_before_file_lookup(self):
        engine = Mock()
        engine.get_model_def.return_value = self.definition
        engine.krea_identity_variants = {"opaque": (self.variant,)}
        scope = {"wgp": engine, "os": os, "JSONResponse": lambda body, status_code: status_code, "Request": object}
        execute(functions("launch.py", "delete_model", "_model_weight_groups", "_is_def_bundled_lora"), scope)
        self.assertTrue(scope["_is_def_bundled_lora"](self.adapter.name))
        self.assertEqual(scope["_model_weight_groups"](self.id, owned_only=True), [])
        self.assertEqual(asyncio.run(scope["delete_model"](self.id, None)), 409)
        engine.fl.locate_file.assert_not_called()
        self.assertTrue(self.base.exists() and self.adapter.exists())

    def test_generation_reuses_same_selection_then_releases_it_for_text_to_image(self):
        generate, = functions("wgp.py", "generate_video")
        start = next(i for i, node in enumerate(generate.body)
                     if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "selection")
        reload_block = next(node for node in generate.body if isinstance(node, ast.If)
                            and ast.unparse(node.test).startswith("model_type != transformer_type or"))
        dispatch = compile(ast.Module([*generate.body[start:start+3], reload_block],
                                      type_ignores=[]), "generate_video", "exec")
        release = Mock()
        load = Mock(return_value=(object(), object()))
        scope = dict(self.scope, identity_selection=self.select, activated_loras=[],
                     _krea_identity_selection=None, _loaded_identity_selection=None,
                     model_kwargs={}, transformer_type=None, profile=3, loaded_profile=3,
                     release_model=release, load_models=load, reload_needed=False,
                     get_model_name=str, send_cmd=Mock(), get_unique_id=Mock(),
                     override_profile=3, output_type="image", generation_preview_mode="rgb",
                     gen={}, offload=Mock())
        for model in [self.id, self.id, "opaque"]:
            scope.update(model_type=model, model_def=self.registry[model])
            exec(dispatch, scope)
            scope["transformer_type"] = model  # load_models publishes its ID after a successful load.
        self.assertEqual([call.args[0] for call in load.call_args_list], [self.id, "opaque"])
        self.assertEqual(release.call_count, 2)
        self.assertIsNone(scope["_loaded_identity_selection"])

    def test_unpublished_offload_is_released_on_loader_failure(self):
        for error in (RuntimeError("CUDA out of memory"), InterruptedError("cancelled")):
            previous, partial = Mock(), Mock()
            backend = SimpleNamespace(last_offload_obj=previous)

            def interrupted(model, **kwargs):
                self.assertEqual(model, self.id)
                self.assertEqual(kwargs["output_type"], "image")
                backend.last_offload_obj = partial
                raise error

            with self.assertRaises(type(error)) as caught:
                identity.load_identity_pipeline(backend, interrupted, self.id, output_type="image")
            self.assertIs(caught.exception, error)
            self.assertIs(backend.last_offload_obj, previous)
            partial.release.assert_called_once()
            previous.release.assert_not_called()
            result = object()
            self.assertIs(identity.load_identity_pipeline(backend, lambda: result), result)

    def test_partial_load_cleanup_then_text_to_image(self):
        # Exercise the same teardown decorator and release_model as generate_video.
        resident = Mock()
        scope = dict(_lora_residency=resident, offload=Mock(), clear_gen_cache=Mock(), gc=Mock())
        execute(functions("wgp.py", "release_model"), scope)
        release_ram = Mock()
        from unittest.mock import patch
        for error in (RuntimeError("vision load failed"), InterruptedError(), MemoryError("GPU OOM")):
            partial = Mock()
            @cleanup_failed_generation(scope["release_model"])
            def load(model):
                self.select(model, [])
                scope.update(wan_model=object(), offloadobj=partial)
                if model == self.id:
                    raise error
                return True
            with patch.dict(sys.modules, {"shared.cuda_memory": SimpleNamespace(release_ram_cache=release_ram)}):
                with self.assertRaises(type(error)):
                    load(self.id)
                self.assertIsNone(scope["wan_model"])
                self.assertIsNone(scope["offloadobj"])
                partial.release.assert_called_once()
                self.assertTrue(scope["reload_needed"])
                self.assertTrue(load("opaque"))
        self.assertEqual(resident.clear.call_count, 3)


if __name__ == "__main__":
    unittest.main()
