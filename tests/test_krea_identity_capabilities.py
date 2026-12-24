"""Model-free tests for Krea discovery and on-demand capability inspection."""
import ast
import gc
import json
import os
import struct
import sys
import tempfile
import unittest
from math import prod
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from services import krea_identity_capabilities as krea


def tensor(shape, dtype="BF16"):
    return {"shape": shape, "dtype": dtype, "data_offsets": [0, 0]}


def write_index(path, tensors, marker=None, payloads=None):
    # Header-only fixtures emulate checkpoint structure; no model is loaded.
    payload = json.dumps(marker).encode() if marker else b""
    if marker:
        tensors["blocks.0.attn.wk.comfy_quant"] = {
            "dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]
        }
    end = len(payload)
    payloads = payloads or {}
    for name, entry in tensors.items():
        if name.endswith(".comfy_quant") and name not in payloads:
            continue
        size = prod(entry["shape"]) * {"BF16": 2, "I8": 1, "U8": 1, "F32": 4, "F8_E4M3": 1, "F8_E5M2": 1}[entry["dtype"]]
        entry["data_offsets"] = [end, end + size]
        end += size
    raw = json.dumps(tensors).encode()
    with path.open("wb") as stream:
        stream.write(struct.pack("<Q", len(raw)) + raw + payload)
        stream.truncate(8 + len(raw) + end)
        for key, data in payloads.items():
            start, stop = tensors[key]["data_offsets"]
            assert len(data) == stop - start
            stream.seek(8 + len(raw) + start)
            stream.write(data)


class KreaDiscoveryTests(unittest.TestCase):
    def test_registry_refresh(self):
        definitions = {"built_in": {"architecture": "krea2_raw"},
                       "legacy": {"architecture": "krea2_raw_edit"},
                       "poc": {"architecture": "krea2_turbo_edit"},
                       "krea2_turbo_fake": {"architecture": "other"}}
        first = krea.discover_variants(definitions)
        self.assertEqual(set(first), {"built_in"})
        self.assertEqual(first["built_in"][0]["edit_architecture"], "krea2_raw_edit")
        definitions["opaque"] = {"architecture": "krea2_turbo", "auto_quantize": True}
        refreshed = krea.discover_variants(definitions)
        self.assertEqual(refreshed["built_in"], first["built_in"])
        self.assertEqual(len({v["variant_id"] for vs in refreshed.values() for v in vs}), 6)
        self.assertEqual(refreshed["opaque"][1]["source_model_type"], "opaque")
        self.assertTrue(definitions["opaque"]["auto_quantize"])
        del definitions["opaque"]
        self.assertEqual(krea.discover_variants(definitions), first)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.base = self.directory / "checkpoint.safetensors"
        self.adapter = self.directory / "adapter.safetensors"
        self.target = "blocks.0.attn.wk"
        self.weights = {"first.weight": tensor([6144, 64]),
                        "blocks.0.attn.wq.weight": tensor([6144, 6144]),
                        self.target + ".weight": tensor([1536, 6144])}
        self.a = "diffusion_model." + self.target + ".lora_A.weight"
        self.b = self.a.replace("lora_A", "lora_B")
        self.factors = {self.a: tensor([128, 6144]), self.b: tensor([1536, 128])}
        self.variant = krea.discover_variants({"custom": {"architecture": "krea2_turbo"}})["custom"][1]
        write_index(self.base, self.weights)
        write_index(self.adapter, self.factors)

    def inspect(self):
        return krea.inspect_variant(self.variant, self.base, self.adapter, None)

    def test_float_and_independent_availability(self):
        result = self.inspect()
        self.assertEqual(result["structural_status"], "structurally_compatible")
        self.assertEqual(result["missing_components"], ["vision_encoder"])
        self.assertEqual(result["generation_verification"], "unverified")
        self.assertEqual(result["target_formats"], ["BF16"])

    def test_quanto_and_convrot(self):
        self.weights.pop(self.target + ".weight")
        self.weights[self.target + ".weight._data"] = tensor([1536, 6144], "I8")
        self.weights[self.target + ".weight._scale"] = tensor([1536, 1])
        write_index(self.base, self.weights)
        self.assertEqual(self.inspect()["target_formats"], ["quanto_int8"])
        del self.weights[self.target + ".weight._data"], self.weights[self.target + ".weight._scale"]
        self.weights[self.target + ".weight"] = tensor([1536, 6144], "I8")
        self.weights[self.target + ".weight_scale"] = tensor([1536, 1], "F32")
        marker = {"format": "int8_tensorwise", "convrot": True, "per_row": True,
                  "convrot_groupsize": 256, "orig_dtype": "torch.bfloat16"}
        write_index(self.base, self.weights, marker)
        self.assertEqual(self.inspect()["target_formats"], ["int8_convrot"])
        marker["convrot_groupsize"] = 7
        write_index(self.base, self.weights, marker)
        self.assertEqual(self.inspect()["structural_status"], "unsupported")

    def write_fp8(self, *, prefix="", marker=None, scale=None, scale_data=None, alias=False, dtype="F8_E4M3"):
        weights = {(key if key.startswith(("text_encoders.", "vae.")) else prefix + key): dict(value)
                   for key, value in self.weights.items()}
        target = prefix + self.target
        weights[target + ".weight"] = tensor([1536, 6144], dtype)
        data = {}
        if marker is not None:
            raw = json.dumps(marker).encode()
            weights[target + ".comfy_quant"] = tensor([len(raw)], "U8")
            data[target + ".comfy_quant"] = raw
        if scale is not None:
            weights[target + ".weight_scale"] = scale
            data[target + ".weight_scale"] = scale_data
            if alias:
                weights[target + ".scale_weight"] = dict(scale)
                data[target + ".scale_weight"] = scale_data
        write_index(self.base, weights, payloads=data)

    def test_e4m3_plain_and_scaled(self):
        self.write_fp8()
        self.assertEqual(self.inspect()["target_formats"], ["fp8_e4m3_plain"])
        self.weights["text_encoders.encoder.norm.weight"] = tensor([8], "F8_E4M3")
        self.weights["vae.decoder.weight"] = tensor([8, 8, 3, 3])
        self.write_fp8(prefix="model.diffusion_model.",
                       marker={"format": "float8_e4m3fn", "full_precision_matrix_mult": True},
                       scale=tensor([], "F32"), scale_data=struct.pack("<f", 0.125))
        result = self.inspect()
        self.assertEqual(result["target_formats"], ["fp8_e4m3_scaled"])
        self.assertEqual(result["generation_verification"], "unverified")

    def test_e4m3_rejects_malformed_and_unverified_descriptors(self):
        marker = {"format": "float8_e4m3fn"}
        scale = {"scale": tensor([], "F32"), "scale_data": struct.pack("<f", 1.0)}
        for kwargs in (
            {"dtype": "F8_E5M2"},
            {"marker": marker},
            scale,
            {"marker": marker, **scale, "alias": True},
            {"marker": {**marker, "full_precision_matrix_mult": "false"}, **scale},
            {"marker": {"format": "int8_tensorwise"}, **scale},
            {"marker": marker, "scale": tensor([], "BF16"), "scale_data": bytes(2)},
            {"marker": marker, "scale": tensor([2], "F32"), "scale_data": bytes(8)},
            *({"marker": marker, **scale, "scale_data": struct.pack("<f", v)}
              for v in (0.0, float("inf"), float("nan"), -0.25)),
        ):
            with self.subTest(kwargs=kwargs):
                self.write_fp8(**kwargs)
                self.assertEqual(self.inspect()["structural_status"], "unsupported")

    def test_duplicate_names_and_late_quantization_override(self):
        self.weights["model.diffusion_model." + self.target + ".weight"] = tensor([1536, 6144])
        self.write_fp8()
        self.assertIn("Ambiguous Krea transformer tensor", self.inspect()["reason"])
        del self.weights["model.diffusion_model." + self.target + ".weight"]
        self.write_fp8()
        self.assertEqual(self.inspect()["structural_status"], "structurally_compatible")
        self.base.with_name("checkpoint_map.json").write_text("{}")
        self.assertIn("unverified quantization override", self.inspect()["reason"])

    def test_replaced_adapter_and_unpaired_factor(self):
        self.assertEqual(self.inspect()["matched_targets"], 1)
        replacement = self.adapter.with_suffix(".new")
        self.factors[self.b] = tensor([1535, 128])
        write_index(replacement, self.factors)
        os.replace(replacement, self.adapter)
        self.assertIn("checkpoint [1536, 6144]", self.inspect()["reason"])
        self.factors.pop(self.a)
        write_index(self.adapter, self.factors)
        self.assertEqual(self.inspect()["structural_status"], "unsupported")

    def test_bad_signature_format_and_missing_files(self):
        self.weights["first.weight"] = tensor([2, 2])
        write_index(self.base, self.weights)
        self.assertIn("signature", self.inspect()["reason"])
        self.weights["first.weight"] = tensor([6144, 64])
        self.weights[self.target + ".weight"] = tensor([1536, 6144], "U8")
        write_index(self.base, self.weights)
        self.assertEqual(self.inspect()["structural_status"], "unsupported")
        self.base.unlink()
        self.adapter.unlink()
        self.assertEqual(self.inspect()["missing_components"], ["checkpoint", "adapter", "vision_encoder"])

    def test_options_use_current_model_and_local_resolvers(self):
        # Exercise the endpoint helper without importing the GPU server.
        app = Path(__file__).resolve().parents[1] / "app"
        tree = ast.parse((app / "launch.py").read_text(encoding="utf8"))
        helper = next(n for n in tree.body if getattr(n, "name", "") == "_krea_identity_options")
        engine = Mock()
        engine.krea_identity_variants = {"custom": (self.variant,)}
        engine.transformer_quantization = "int8"
        engine.transformer_dtype_policy = ""
        engine.get_model_filename.return_value = "imported.safetensors"
        engine.get_compatible_local_model_filename.return_value = self.base
        engine.get_model_def.return_value = {"vision_encoder_filename": "vision.safetensors"}
        engine.fl.locate_file.return_value = None
        engine.resolve_lora_path.return_value = self.adapter
        scope = {"wgp": engine}
        exec(compile(ast.Module([helper], type_ignores=[]), "launch.py", "exec"), scope)
        options = scope["_krea_identity_options"]
        self.assertEqual(options("unrelated"), {})
        engine.get_model_filename.assert_not_called()
        result, = options("custom")["krea_identity_variants"]
        self.assertEqual(result["structural_status"], "structurally_compatible")
        self.assertEqual(result["missing_components"], ["vision_encoder"])
        engine.get_model_filename.assert_called_once_with("custom", "int8", "")
        engine.get_compatible_local_model_filename.assert_called_once_with("imported.safetensors", "custom")
        engine.resolve_lora_path.assert_called_once_with("custom", krea.ADAPTERS["v2_r128"])

    def test_second_inspection_reuses_headers(self):
        with patch.object(krea, "read_safetensors_header", wraps=krea.read_safetensors_header) as read:
            self.inspect()
            self.inspect()
            self.assertEqual(read.call_count, 2)


class KreaFP8NumericsTests(unittest.TestCase):
    def test_plain_and_scaled_e4m3_keep_additive_lora(self):
        import torch
        from safetensors.torch import save_file
        from torch import nn

        from mmgp import offload, quant_router
        from models.krea2.checkpoint_names import normalize_transformer_keys
        from shared.qtypes.scaled_fp8 import ScaledFP8WeightTensor

        weight = torch.tensor([[1., -2., 0.5, 3.], [0., 1., -1., 2.]])
        a = torch.tensor([[0., 1., 2., 0.]])
        b = torch.tensor([[0.5], [1.]])
        x = torch.tensor([[1., 2., 3., -1.]])
        cases = [
            ("", 1., None),
            ("model.diffusion_model.", 0.25, {"format": "float8_e4m3fn", "full_precision_matrix_mult": True}),
        ]
        for prefix, scale, marker in cases:
            with self.subTest(scale=scale), tempfile.TemporaryDirectory() as folder:
                base, adapter = (Path(folder) / name for name in ("base.safetensors", "lora.safetensors"))
                tensors = {prefix + "proj.weight": weight.to(torch.float8_e4m3fn)}
                if marker:
                    tensors[prefix + "proj.comfy_quant"] = torch.tensor(list(json.dumps(marker).encode()), dtype=torch.uint8)
                    tensors[prefix + "proj.weight_scale"] = torch.tensor(scale)
                save_file(tensors, str(base))
                save_file({"proj.lora_A.weight": a, "proj.lora_B.weight": b}, str(adapter))
                model = nn.Module()
                model.proj = nn.Linear(4, 2, bias=False)
                model._force_device = "cpu"
                # Use the FP8 handler Maestro registers, without starting WanGP.
                with patch.object(quant_router, "_HANDLER_MODULES", ["shared.qtypes.scaled_fp8"]), patch.object(
                    quant_router, "_QTYPE_QMODULE_CACHE", None
                ):
                    offload.load_model_data(model, str(base), preprocess_sd=normalize_transformer_keys,
                                            default_dtype=torch.float32, verboseLevel=0)
                self.assertIsInstance(model.proj.weight, ScaledFP8WeightTensor)
                expected_base = nn.functional.linear(x, weight * scale)
                torch.testing.assert_close(model.proj(x), expected_base)
                model._loras_model_data = {}
                model._loras_model_shortcuts = {}
                manager = object.__new__(offload.offload)
                layer = model.proj
                layer.forward = manager.hook_lora(layer, model, "transformer", model._loras_model_data,
                                                  model._loras_model_shortcuts, "proj")
                layer._mm_manager = manager
                offload.load_loras_into_model(model, [str(adapter)], [1.0], verboseLevel=0)
                self.assertEqual(model._loras_errors, [])
                self.assertEqual(len(model._loras_active_adapters), 1)
                # Use CPU factors in the slots normally populated after GPU offload.
                for data in model._loras_model_data.values():
                    for key, factors in tuple(data.items()):
                        data[key + "_GPU"] = factors
                torch.testing.assert_close(model.proj(x), expected_base + (x @ a.T) @ b.T)
                self.assertEqual(layer.weight._force_full_precision_mm, bool(marker))
                # Release MMGP's memory-mapped tensors before Windows removes the fixture.
                del layer, model, manager, data, factors
                gc.collect()


if __name__ == "__main__":
    unittest.main()
