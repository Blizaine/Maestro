"""Model-free regressions for safe CivitAI checkpoint imports."""
from __future__ import annotations

import importlib.util
import json
import os
import struct
import sys
import tempfile
import unittest


_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_APP_DIR = os.path.join(_ROOT, "app")
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)
_MODULE_PATH = os.path.join(
    _ROOT, "app", "services", "checkpoint_compatibility.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "maestro_checkpoint_compatibility", _MODULE_PATH
)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("Could not load checkpoint compatibility module")
compatibility = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = compatibility
_SPEC.loader.exec_module(compatibility)


FLUX1_SHAPES = {
    "img_in.weight": (3072, 64),
    "txt_in.weight": (3072, 4096),
    "double_blocks.0.img_attn.qkv.weight": (9216, 3072),
}
FLUX2_DEV_SHAPES = {
    "img_in.weight": (6144, 128),
    "txt_in.weight": (6144, 15360),
    "double_blocks.0.img_attn.qkv.weight": (18432, 6144),
}
KLEIN4_SHAPES = {
    "img_in.weight": (3072, 128),
    "txt_in.weight": (3072, 7680),
    "double_blocks.0.img_attn.qkv.weight": (9216, 3072),
}
KLEIN9_SHAPES = {
    "img_in.weight": (4096, 128),
    "txt_in.weight": (4096, 12288),
    "double_blocks.0.img_attn.qkv.weight": (12288, 4096),
}
KREA2_SHAPES = {
    "first.weight": (6144, 64),
    "blocks.0.attn.wq.weight": (6144, 6144),
    "blocks.0.attn.wk.weight": (1536, 6144),
}


def _write_safetensors(path: str, shapes: dict[str, tuple[int, ...]]) -> None:
    header = {
        key: {
            "dtype": "F16",
            "shape": list(shape),
            "data_offsets": [0, 2],
        }
        for key, shape in shapes.items()
    }
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        handle.write(b"\0\0")


def _krea2_nvfp4_descriptors() -> dict[str, tuple[str, tuple[int, ...]]]:
    return {
        "first.weight": ("BF16", (6144, 64)),
        "blocks.0.attn.wq.weight": ("U8", (6144, 3072)),
        "blocks.0.attn.wq.weight_scale": ("F8_E4M3", (6144, 384)),
        "blocks.0.attn.wq.weight_scale_2": ("F32", ()),
        "blocks.0.attn.wk.weight": ("U8", (1536, 3072)),
        "blocks.0.attn.wk.weight_scale": ("F8_E4M3", (1536, 384)),
        "blocks.0.attn.wk.weight_scale_2": ("F32", ()),
    }


def _write_safetensors_descriptors(
    path: str,
    descriptors: dict[str, tuple[str, tuple[int, ...]]],
    *,
    metadata: dict[str, str] | None = None,
    payloads: dict[str, bytes] | None = None,
) -> None:
    payloads = payloads or {}
    header = {"__metadata__": metadata} if metadata else {}
    payload = bytearray()
    for key, (dtype, shape) in descriptors.items():
        value = payloads.get(key, b"\0\0")
        start = len(payload)
        payload.extend(value)
        header[key] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [start, len(payload)],
        }
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        handle.write(payload)


MINIMAX_H3_IMAGE_SHAPES = {
    "video_patch_proj.weight": (5376, 96),
    "condition_proj.weight": (5376, 5120),
    "blocks.0.attn.qkv_proj.weight": (21504, 5376),
    "final_layer.video_out.weight": (576, 5376),
    "final_layer.video_out.bias": (576,),
}
MING_IMAGE_DESIGN_SHAPES = {
    "layers.0.attention.to_q.weight": (3840, 3840),
    "layers.0.feed_forward.w1.weight": (10240, 3840),
    "all_final_layer.2-1.linear.weight": (64, 3840),
}
IDEOGRAM4_SHAPES = {
    "input_proj.weight": (4608, 128),
    "layers.0.attention.qkv.weight": (13824, 4608),
    "layers.0.feed_forward.w1.weight": (12288, 4608),
    "final_layer.linear.weight": (128, 4608),
}
H3_IMAGE_METADATA = {
    "config": json.dumps(
        {
            "transformer": {
                "pdd_steps": 6,
                "pdd_sigmas": [
                    1.0,
                    0.9675236940383911,
                    0.8875485062599182,
                    0.75,
                    0.5327739119529724,
                    0.23200887441635132,
                    0.0,
                ],
                "qkv_layout": "grouped",
            }
        }
    )
}


class TestCheckpointMappings(unittest.TestCase):
    def test_every_allowlisted_target_has_a_matching_shipped_template(self):
        for targets in compatibility._CHECKPOINT_TARGETS.values():
            for target in targets:
                with self.subTest(template=target.template_model_type):
                    path = os.path.join(
                        _ROOT,
                        "app",
                        "defaults",
                        f"{target.template_model_type}.json",
                    )
                    self.assertTrue(os.path.isfile(path))
                    with open(path, "r", encoding="utf-8") as handle:
                        definition = json.load(handle)
                    self.assertEqual(
                        definition["model"]["architecture"],
                        target.architecture,
                    )

    def test_unknown_and_sdxl_bases_are_not_assigned_a_pipeline(self):
        self.assertEqual(
            compatibility.checkpoint_targets_for_base("SDXL 1.0"), ()
        )
        self.assertEqual(
            compatibility.checkpoint_targets_for_base("Unknown Future Model"),
            (),
        )
        self.assertIn(
            "not supported",
            compatibility.unsupported_checkpoint_reason("SDXL 1.0"),
        )

    def test_ltx_versions_map_to_their_actual_generations(self):
        ltx20 = compatibility.checkpoint_targets_for_base("LTXV2")
        ltx23 = compatibility.checkpoint_targets_for_base("LTXV 2.3")
        self.assertEqual(ltx20[0].architecture, "ltx2_19B")
        self.assertEqual(ltx23[0].architecture, "ltx2_22B")

    def test_only_ambiguous_verified_family_requires_user_choice(self):
        krea = compatibility.checkpoint_targets_for_base("Krea 2")
        self.assertEqual(
            {target.architecture for target in krea},
            {"krea2_raw", "krea2_turbo"},
        )
        self.assertIsNone(
            compatibility.suggested_checkpoint_architecture("Krea 2")
        )
        self.assertEqual(
            compatibility.suggested_checkpoint_architecture("Flux.1 D"),
            "flux",
        )

    def test_metadata_gate_rejects_cross_family_selection(self):
        with self.assertRaisesRegex(
            compatibility.CheckpointCompatibilityError,
            "compatible with flux, not 'flux2_dev'",
        ):
            compatibility.ensure_allowed_checkpoint_target(
                "Flux.1 D", "flux2_dev"
            )

    def test_explicit_krea_turbo_label_selects_only_its_turbo_recipe(self):
        targets = compatibility.checkpoint_targets_for_base("Krea 2 Turbo")
        self.assertEqual([target.architecture for target in targets], ["krea2_turbo"])
        self.assertEqual(compatibility.suggested_checkpoint_architecture("  KREA 2  TURBO "), "krea2_turbo")
        self.assertEqual(compatibility.checkpoint_template_model_type("Krea 2 Turbo", "krea2_turbo"), "krea2_turbo")
        with self.assertRaises(compatibility.CheckpointCompatibilityError):
            compatibility.ensure_allowed_checkpoint_target("Krea 2 Turbo", "krea2_raw")

    def test_new_image_bases_map_to_their_native_templates(self):
        self.assertEqual(
            [(target.architecture, target.template_model_type) for target in compatibility.checkpoint_targets_for_base("MiniMax H3 Image")],
            [("h3_image", "h3_image")],
        )
        self.assertEqual(
            [(target.architecture, target.template_model_type) for target in compatibility.checkpoint_targets_for_base("Ideogram 4.0")],
            [("ideogram4_fp8", "ideogram4_fp8")],
        )

    def test_ming_design_releases_keep_distinct_target_ids_and_templates(self):
        release_01 = compatibility.checkpoint_targets_for_base("Ming Image Design 0.1")
        release_02 = compatibility.checkpoint_targets_for_base("Ming Image Design 0.2")
        self.assertEqual(len(release_01), 1)
        self.assertEqual(len(release_02), 1)
        self.assertEqual(release_01[0].architecture, "ming_image_0_1_design")
        self.assertEqual(release_02[0].architecture, "ming_image_0_1_design")
        self.assertEqual(release_01[0].target_id, None)
        self.assertEqual(release_02[0].target_id, "ming_image_0_2_design")
        self.assertEqual(
            compatibility.checkpoint_template_model_type(
                "Ming Image Design 0.1", "ming_image_0_1_design"
            ),
            "ming_image_0_1_design",
        )
        self.assertEqual(
            compatibility.checkpoint_template_model_type(
                "Ming Image Design 0.2",
                "ming_image_0_1_design",
                "ming_image_0_2_design",
            ),
            "ming_image_0_2_design",
        )
        self.assertEqual(compatibility.checkpoint_targets_for_base("Ming Image Design-Layer 0.1"), ())
        self.assertEqual(compatibility.checkpoint_targets_for_base("Ming Image Design"), ())

    def test_ltx_25_requires_target_id_for_shared_runtime_architecture(self):
        targets = compatibility.checkpoint_targets_for_base("LTXV 2.5")
        self.assertEqual(
            [(target.architecture, target.template_model_type, target.target_id or target.architecture) for target in targets],
            [
                ("ltx2_25", "ltx2_25", "ltx2_25"),
                ("ltx2_25", "ltx2_25_dev", "ltx2_25_dev"),
            ],
        )
        self.assertIsNone(
            compatibility.checkpoint_template_model_type("LTXV 2.5", "ltx2_25")
        )
        self.assertEqual(
            compatibility.checkpoint_template_model_type(
                "LTXV 2.5", "ltx2_25", "ltx2_25_dev"
            ),
            "ltx2_25_dev",
        )


class TestCheckpointTensorSignatures(unittest.TestCase):
    def _validate(
        self,
        shapes: dict[str, tuple[int, ...]],
        base_model: str,
        architecture: str,
    ) -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoint.safetensors")
            _write_safetensors(path, shapes)
            return compatibility.validate_checkpoint_file(
                path, base_model, architecture
            )

    def _validate_descriptors(
        self,
        descriptors: dict[str, tuple[str, tuple[int, ...]]],
        base_model: str = "Krea 2 Turbo",
        architecture: str = "krea2_turbo",
    ) -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoint.safetensors")
            _write_safetensors_descriptors(path, descriptors)
            return compatibility.validate_checkpoint_file(
                path, base_model, architecture
            )

    def test_flux1_cannot_be_registered_as_flux2(self):
        receipt = self._validate(FLUX1_SHAPES, "Flux.1 D", "flux")
        self.assertEqual(receipt["architecture"], "flux")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoint.safetensors")
            _write_safetensors(path, FLUX1_SHAPES)
            with self.assertRaisesRegex(
                compatibility.CheckpointCompatibilityError,
                "compatible with flux, not 'flux2_dev'",
            ):
                compatibility.validate_checkpoint_file(
                    path, "Flux.1 D", "flux2_dev"
                )

    def test_krea_turbo_label_keeps_tensor_validation_and_format_gate(self):
        receipt = self._validate(KREA2_SHAPES, "Krea 2 Turbo", "krea2_turbo")
        self.assertEqual(receipt["architecture"], "krea2_turbo")
        with self.assertRaisesRegex(compatibility.CheckpointCompatibilityError, "not the selected krea2_turbo"):
            self._validate(FLUX1_SHAPES, "Krea 2 Turbo", "krea2_turbo")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoint.gguf")
            _write_safetensors(path, KREA2_SHAPES)
            with self.assertRaisesRegex(compatibility.CheckpointCompatibilityError, "SafeTensor files only"):
                compatibility.validate_checkpoint_file(path, "Krea 2 Turbo", "krea2_turbo")

    def test_krea_nvfp4_tensorcore_scales_recover_only_known_logical_anchors(self):
        expected_shapes = {
            "first.weight": (6144, 64),
            "blocks.0.attn.wq.weight": (6144, 6144),
            "blocks.0.attn.wk.weight": (1536, 6144),
        }
        for prefix in ("", "model.diffusion_model."):
            with self.subTest(prefix=prefix):
                descriptors = {
                    prefix + key: descriptor
                    for key, descriptor in _krea2_nvfp4_descriptors().items()
                }
                with tempfile.TemporaryDirectory() as directory:
                    path = os.path.join(directory, "checkpoint.safetensors")
                    _write_safetensors_descriptors(path, descriptors)
                    shapes = compatibility._tensor_shapes(
                        compatibility.read_safetensors_header(path)
                    )
                    for key, expected in expected_shapes.items():
                        self.assertEqual(shapes[key], expected)
                    self.assertEqual(
                        set(compatibility.detect_checkpoint_architectures(path)),
                        {"krea2_raw", "krea2_turbo"},
                    )
                    receipt = compatibility.validate_checkpoint_file(
                        path, "Krea 2 Turbo", "krea2_turbo"
                    )
                    self.assertEqual(receipt["architecture"], "krea2_turbo")
                    with self.assertRaisesRegex(
                        compatibility.CheckpointCompatibilityError,
                        "compatible with krea2_turbo, not 'krea2_raw'",
                    ):
                        compatibility.validate_checkpoint_file(
                            path, "Krea 2 Turbo", "krea2_raw"
                        )

    def test_krea_nvfp4_requires_every_exact_sidecar_and_valid_tile_geometry(self):
        cases = {
            "missing weight_scale": lambda d: d.pop("blocks.0.attn.wq.weight_scale"),
            "missing weight_scale_2": lambda d: d.pop("blocks.0.attn.wq.weight_scale_2"),
            "wrong weight_scale dtype": lambda d: d.__setitem__(
                "blocks.0.attn.wq.weight_scale", ("F16", (6144, 384))
            ),
            "wrong weight_scale rows": lambda d: d.__setitem__(
                "blocks.0.attn.wq.weight_scale", ("F8_E4M3", (6016, 384))
            ),
            "wrong weight_scale groups": lambda d: d.__setitem__(
                "blocks.0.attn.wq.weight_scale", ("F8_E4M3", (6144, 383))
            ),
            "non-scalar weight_scale_2": lambda d: d.__setitem__(
                "blocks.0.attn.wq.weight_scale_2", ("F32", (1,))
            ),
            "wrong weight_scale_2 dtype": lambda d: d.__setitem__(
                "blocks.0.attn.wq.weight_scale_2", ("F16", ())
            ),
            "rows not 128 aligned": lambda d: (
                d.__setitem__("blocks.0.attn.wq.weight", ("U8", (6143, 3072))),
                d.__setitem__("blocks.0.attn.wq.weight_scale", ("F8_E4M3", (6143, 384))),
            ),
            "K not 64 aligned": lambda d: (
                d.__setitem__("blocks.0.attn.wq.weight", ("U8", (6144, 3071))),
                d.__setitem__("blocks.0.attn.wq.weight_scale", ("F8_E4M3", (6144, 383))),
            ),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                descriptors = _krea2_nvfp4_descriptors()
                mutate(descriptors)
                with self.assertRaises(
                    compatibility.CheckpointCompatibilityError
                ):
                    self._validate_descriptors(descriptors)

    def test_krea_raw_u8_and_unrelated_u8_shapes_are_not_expanded(self):
        descriptors = _krea2_nvfp4_descriptors()
        descriptors["blocks.0.attn.wq.weight"] = ("U8", (6144, 6144))
        descriptors.pop("blocks.0.attn.wq.weight_scale")
        descriptors.pop("blocks.0.attn.wq.weight_scale_2")
        # An unidentified U8 tensor cannot claim the expected logical size.
        with self.assertRaises(
            compatibility.CheckpointCompatibilityError
        ):
            self._validate_descriptors(descriptors)

        header = {
            "img_in.weight": {
                "dtype": "U8",
                "shape": [6144, 3072],
            },
            "img_in.weight_scale": {
                "dtype": "F8_E4M3",
                "shape": [6144, 384],
            },
            "img_in.weight_scale_2": {
                "dtype": "F32",
                "shape": [],
            },
        }
        self.assertEqual(
            compatibility._tensor_shapes(header)["img_in.weight"],
            (6144, 3072),
        )

    def test_quanto_weight_data_shape_normalization_is_unchanged(self):
        header = {
            "blocks.0.attn.wq.weight._data": {
                "dtype": "U8",
                "shape": [6144, 6144],
            }
        }
        self.assertEqual(
            compatibility._tensor_shapes(header)["blocks.0.attn.wq.weight"],
            (6144, 6144),
        )

    def test_flux2_variants_do_not_share_incompatible_shapes(self):
        self._validate(FLUX2_DEV_SHAPES, "Flux.2 D", "flux2_dev")
        self._validate(KLEIN4_SHAPES, "Flux.2 Klein 4B", "flux2_klein_4b")
        self._validate(KLEIN9_SHAPES, "Flux.2 Klein 9B", "flux2_klein_9b")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "klein4.safetensors")
            _write_safetensors(path, KLEIN4_SHAPES)
            with self.assertRaisesRegex(
                compatibility.CheckpointCompatibilityError,
                "matches flux2_klein_4b, not the selected flux2_klein_9b",
            ):
                compatibility.validate_checkpoint_file(
                    path, "Flux.2 Klein 9B", "flux2_klein_9b"
                )

    def test_wrapped_and_quantized_tensor_names_are_normalized(self):
        wrapped = {
            f"model.diffusion_model.{key}._data": shape
            for key, shape in FLUX2_DEV_SHAPES.items()
        }
        self._validate(wrapped, "Flux.2 D", "flux2_dev")

    def test_non_safetensors_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "checkpoint.bin")
            _write_safetensors(path, FLUX1_SHAPES)
            with self.assertRaisesRegex(
                compatibility.CheckpointCompatibilityError,
                "SafeTensor files only",
            ):
                compatibility.validate_checkpoint_file(
                    path, "Flux.1 D", "flux"
                )

    def test_tensor_offsets_cannot_extend_past_downloaded_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "truncated.safetensors")
            header = {
                "img_in.weight": {
                    "dtype": "F16",
                    "shape": [3072, 64],
                    "data_offsets": [0, 100],
                }
            }
            encoded = json.dumps(header).encode("utf-8")
            with open(path, "wb") as handle:
                handle.write(struct.pack("<Q", len(encoded)))
                handle.write(encoded)
                handle.write(b"\0\0")
            with self.assertRaisesRegex(
                compatibility.CheckpointCompatibilityError,
                "outside the downloaded payload",
            ):
                compatibility.read_safetensors_header(path)


class TestNativeImageCheckpointSignatures(unittest.TestCase):
    @staticmethod
    def _descriptors(
        shapes: dict[str, tuple[int, ...]], *, fp32: set[str] | None = None
    ) -> dict[str, tuple[str, tuple[int, ...]]]:
        fp32 = fp32 or set()
        return {
            key: ("F32" if key in fp32 else "BF16", shape)
            for key, shape in shapes.items()
        }

    def _validate(
        self,
        shapes: dict[str, tuple[int, ...]],
        base_model: str,
        architecture: str,
        *,
        metadata: dict[str, str] | None = None,
        filename: str = "checkpoint.safetensors",
        target_id: str | None = None,
        descriptors: dict[str, tuple[str, tuple[int, ...]]] | None = None,
        payloads: dict[str, bytes] | None = None,
    ) -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, filename)
            _write_safetensors_descriptors(
                path,
                descriptors or self._descriptors(shapes),
                metadata=metadata,
                payloads=payloads,
            )
            return compatibility.validate_checkpoint_file(
                path,
                base_model,
                architecture,
                filename=filename,
                target_id=target_id,
            )

    def _h3_image_descriptors(self):
        return self._descriptors(
            MINIMAX_H3_IMAGE_SHAPES,
            fp32={
                "final_layer.video_out.weight",
                "final_layer.video_out.bias",
            },
        )

    def _h3_image_int8_descriptors(self):
        descriptors = self._h3_image_descriptors()
        qkv = "blocks.0.attn.qkv_proj"
        descriptors[qkv + ".weight"] = ("I8", (21504, 5376))
        descriptors[qkv + ".weight_scale"] = ("F32", (21504, 1))
        marker_key = qkv + ".comfy_quant"
        marker = json.dumps(
            {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
        ).encode("utf-8")
        descriptors[marker_key] = ("U8", (len(marker),))
        return descriptors, {marker_key: marker}

    def _ming_int8_descriptors(self, *, marker: bool):
        descriptors = self._descriptors(MING_IMAGE_DESIGN_SHAPES)
        descriptors["layers.0.attention.to_q.weight"] = ("I8", (3840, 3840))
        descriptors["layers.0.attention.to_q.weight_scale"] = ("F32", (3840, 1))
        payloads = {}
        if marker:
            marker_key = "layers.0.attention.to_q.comfy_quant"
            marker = json.dumps(
                {"format": "int8_convrot", "convrot": True, "convrot_groupsize": 64}
            ).encode("utf-8")
            descriptors[marker_key] = ("U8", (len(marker),))
            payloads[marker_key] = marker
        return descriptors, payloads

    def test_minimax_h3_image_accepts_its_complete_native_transformer(self):
        receipt = self._validate(
            MINIMAX_H3_IMAGE_SHAPES,
            "MiniMax H3 Image",
            "h3_image",
            metadata=H3_IMAGE_METADATA,
            descriptors=self._h3_image_descriptors(),
        )
        self.assertEqual(receipt["architecture"], "h3_image")
        self.assertEqual(receipt["quantization_format"], "dense")
        self.assertEqual(receipt["target_id"], "h3_image")

    def test_minimax_h3_image_accepts_released_int8_convrot_projection_layout(self):
        descriptors, payloads = self._h3_image_int8_descriptors()
        receipt = self._validate(
            MINIMAX_H3_IMAGE_SHAPES,
            "MiniMax H3 Image",
            "h3_image",
            metadata=H3_IMAGE_METADATA,
            descriptors=descriptors,
            payloads=payloads,
        )
        self.assertEqual(receipt["quantization_format"], "int8_convrot")

    def test_minimax_h3_image_rejects_video_family_audio_and_non_native_metadata(self):
        for metadata, extra, message in (
            (
                {
                    "config": json.dumps(
                        {"transformer": {"pdd_steps": 4, "pdd_sigmas": [1, 0.5, 0]}}
                    )
                },
                {},
                "native six-step grid",
            ),
            (
                {
                    "config": json.dumps(
                        {
                            "transformer": {
                                **json.loads(H3_IMAGE_METADATA["config"])["transformer"],
                                "qkv_layout": "interleaved",
                            }
                        }
                    )
                },
                {},
                "requires grouped QKV rows",
            ),
            (
                {**H3_IMAGE_METADATA, "quantization_format": "nvfp4"},
                {},
                "does not support SafeTensor quantization format 'nvfp4'",
            ),
            (
                H3_IMAGE_METADATA,
                {"audio_out.weight": (1024, 5376)},
                "audio transformer weights",
            ),
        ):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as directory:
                descriptors = self._h3_image_descriptors()
                for key, shape in extra.items():
                    descriptors[key] = ("BF16", shape)
                path = os.path.join(directory, "h3_image.safetensors")
                _write_safetensors_descriptors(
                    path, descriptors, metadata=metadata
                )
                with self.assertRaisesRegex(
                    compatibility.CheckpointCompatibilityError, message
                ):
                    compatibility.validate_checkpoint_file(
                        path, "MiniMax H3 Image", "h3_image"
                    )

    def test_minimax_h3_image_rejects_h3_video_selection_and_individual_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "h3_image.safetensors")
            _write_safetensors_descriptors(
                path,
                self._h3_image_descriptors(),
                metadata=H3_IMAGE_METADATA,
            )
            with self.assertRaisesRegex(
                compatibility.CheckpointCompatibilityError,
                "compatible with h3_image, not 'minimax_h3'",
            ):
                compatibility.validate_checkpoint_file(
                    path, "MiniMax H3 Image", "minimax_h3"
                )
            with self.assertRaisesRegex(
                compatibility.CheckpointCompatibilityError,
                "sharded SafeTensor files cannot be imported individually",
            ):
                compatibility.validate_checkpoint_file(
                    path,
                    "MiniMax H3 Image",
                    "h3_image",
                    filename="h3_image-00001-of-00002.safetensors",
                )

    def test_minimax_h3_image_rejects_three_way_attention_projection_shape(self):
        descriptors = self._h3_image_descriptors()
        descriptors["blocks.0.attn.qkv_proj.weight"] = ("BF16", (16128, 5376))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "h3_image.safetensors")
            _write_safetensors_descriptors(
                path, descriptors, metadata=H3_IMAGE_METADATA
            )
            with self.assertRaisesRegex(
                compatibility.CheckpointCompatibilityError,
                "do not match Maestro's verified h3_image native transformer layout",
            ):
                compatibility.validate_checkpoint_file(
                    path, "MiniMax H3 Image", "h3_image"
                )

    def test_ming_design_01_and_02_use_the_shared_loader_with_exact_target_id(self):
        receipt_01 = self._validate(
            MING_IMAGE_DESIGN_SHAPES,
            "Ming Image Design 0.1",
            "ming_image_0_1_design",
        )
        receipt_02 = self._validate(
            MING_IMAGE_DESIGN_SHAPES,
            "Ming Image Design 0.2",
            "ming_image_0_1_design",
            target_id="ming_image_0_2_design",
        )
        self.assertEqual(receipt_01["target_id"], "ming_image_0_1_design")
        self.assertEqual(receipt_02["target_id"], "ming_image_0_2_design")
        self.assertEqual(receipt_01["quantization_format"], "dense")
        self.assertEqual(receipt_02["quantization_format"], "dense")
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "ming.safetensors")
            _write_safetensors_descriptors(
                path, self._descriptors(MING_IMAGE_DESIGN_SHAPES)
            )
            with self.assertRaisesRegex(
                compatibility.CheckpointCompatibilityError,
                "not a verified choice",
            ):
                compatibility.validate_checkpoint_file(
                    path,
                    "Ming Image Design 0.1",
                    "ming_image_0_1_design",
                    target_id="ming_image_0_2_design",
                )

    def test_ming_design_accepts_supported_int8_convrot_and_rejects_unmarked_int8(self):
        descriptors, payloads = self._ming_int8_descriptors(marker=True)
        receipt = self._validate(
            MING_IMAGE_DESIGN_SHAPES,
            "Ming Image Design 0.2",
            "ming_image_0_1_design",
            target_id="ming_image_0_2_design",
            descriptors=descriptors,
            payloads=payloads,
            metadata={
                "quantization_format": "int8_convrot",
                "convrot_format": "comfy_quant_v1",
            },
        )
        self.assertEqual(receipt["quantization_format"], "int8_convrot")
        bad_descriptors, _ = self._ming_int8_descriptors(marker=False)
        with self.assertRaisesRegex(
            compatibility.CheckpointCompatibilityError,
            "without a supported ConvRot marker and group size",
        ):
            self._validate(
                MING_IMAGE_DESIGN_SHAPES,
                "Ming Image Design 0.1",
                "ming_image_0_1_design",
                descriptors=bad_descriptors,
            )

    def test_ming_layer_checkpoint_cannot_be_imported_as_design(self):
        shapes = {
            **MING_IMAGE_DESIGN_SHAPES,
            "x_pad_token": (1, 3840),
            "cap_pad_token": (1, 3840),
        }
        with self.assertRaisesRegex(
            compatibility.CheckpointCompatibilityError,
            "Ming Design-Layer checkpoints",
        ):
            self._validate(shapes, "Ming Image Design 0.1", "ming_image_0_1_design")

    def test_ideogram4_accepts_dense_and_scaled_fp8_transformers(self):
        dense = self._validate(IDEOGRAM4_SHAPES, "Ideogram 4.0", "ideogram4_fp8")
        self.assertEqual(dense["quantization_format"], "dense")
        descriptors = self._descriptors(IDEOGRAM4_SHAPES)
        payloads = {}
        for key, shape in IDEOGRAM4_SHAPES.items():
            descriptors[key] = ("F8_E4M3", shape)
            scale_key = key[: -len(".weight")] + ".weight_scale"
            descriptors[scale_key] = ("F32", ())
            marker_key = key[: -len(".weight")] + ".comfy_quant"
            marker = json.dumps({"format": "float8_e4m3fn"}).encode("utf-8")
            descriptors[marker_key] = ("U8", (len(marker),))
            payloads[marker_key] = marker
        fp8 = self._validate(
            IDEOGRAM4_SHAPES,
            "Ideogram 4.0",
            "ideogram4_fp8",
            descriptors=descriptors,
            metadata={"model_type": "ideogram4_cond"},
            payloads=payloads,
        )
        self.assertEqual(fp8["quantization_format"], "scaled_fp8")

    def test_ideogram4_rejects_integer_quantization_unconditional_and_shards(self):
        bad_descriptors = self._descriptors(IDEOGRAM4_SHAPES)
        bad_descriptors["input_proj.weight"] = ("I8", (4608, 128))
        bad_descriptors["input_proj.weight_scale"] = ("F32", (4608, 1))
        with self.assertRaisesRegex(
            compatibility.CheckpointCompatibilityError,
            "supports dense and scaled FP8 SafeTensors, not INT8 ConvRot",
        ):
            self._validate(
                IDEOGRAM4_SHAPES,
                "Ideogram 4.0",
                "ideogram4_fp8",
                descriptors=bad_descriptors,
            )
        for filename, expected in (
            ("ideogram4_unconditional.safetensors", "conditional transformer file"),
            ("ideogram4-00001-of-00002.safetensors", "sharded SafeTensor files"),
        ):
            with self.subTest(filename=filename), self.assertRaisesRegex(
                compatibility.CheckpointCompatibilityError, expected
            ):
                self._validate(
                    IDEOGRAM4_SHAPES,
                    "Ideogram 4.0",
                    "ideogram4_fp8",
                    filename=filename,
                )


class TestLTX25CompatibilityIntegration(unittest.TestCase):
    @staticmethod
    def _descriptors():
        descriptors = {
            "patchify_proj.weight": ("BF16", (4096, 128)),
            "audio_patchify_proj.weight": ("BF16", (2048, 128)),
            "proj_out.weight": ("BF16", (128, 4096)),
            "audio_proj_out.weight": ("BF16", (128, 2048)),
            "adaln_single.emb.timestep_embedder.linear_1.weight": (
                "BF16",
                (4096, 256),
            ),
        }
        per_block = {
            "attn1.to_q.weight": (4096, 4096),
            "audio_attn1.to_q.weight": (2048, 2048),
            "ff.net.0.proj.weight": (16384, 4096),
            "ff.net.2.weight": (4096, 16384),
            "audio_ff.net.0.proj.weight": (8192, 2048),
            "audio_ff.net.2.weight": (2048, 8192),
        }
        for block in range(48):
            descriptors.update(
                {
                    f"transformer_blocks.{block}.{name}": ("BF16", shape)
                    for name, shape in per_block.items()
                }
            )
        return descriptors

    def _validate(
        self,
        target_id: str | None,
        descriptors: dict[str, tuple[str, tuple[int, ...]]] | None = None,
    ) -> dict:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "ltx25.safetensors")
            _write_safetensors_descriptors(path, descriptors or self._descriptors())
            return compatibility.validate_checkpoint_file(
                path,
                "LTXV 2.5",
                "ltx2_25",
                target_id=target_id,
            )

    def test_ltx25_native_validator_receipt_preserves_distilled_and_dev_ids(self):
        distilled = self._validate("ltx2_25")
        dev = self._validate("ltx2_25_dev")
        self.assertEqual(distilled["quantization_format"], "dense")
        self.assertEqual(distilled["target_id"], "ltx2_25")
        self.assertEqual(dev["quantization_format"], "dense")
        self.assertEqual(dev["target_id"], "ltx2_25_dev")
        with self.assertRaisesRegex(
            compatibility.CheckpointCompatibilityError,
            "more than one 'ltx2_25' target",
        ):
            self._validate(None)

    def test_ltx25_native_validator_errors_are_checkpoint_compatibility_errors(self):
        descriptors = self._descriptors()
        del descriptors["transformer_blocks.47.ff.net.2.weight"]
        with self.assertRaisesRegex(
            compatibility.CheckpointCompatibilityError,
            "missing or has an incompatible tensor",
        ):
            self._validate("ltx2_25", descriptors)


class TestLegacyCheckpointQuarantine(unittest.TestCase):
    def _definition(
        self,
        *,
        architecture: str,
        base_model: str,
        filename: str,
        visible: bool = True,
    ) -> dict:
        return {
            "model": {
                "name": "Imported checkpoint",
                "architecture": architecture,
                "visible": visible,
                "URLs": [filename],
                "civitai": {
                    "modelType": "Checkpoint",
                    "baseModel": base_model,
                    "filename": filename,
                },
            }
        }

    def test_bad_legacy_registration_is_hidden_without_deleting_weights(self):
        with tempfile.TemporaryDirectory() as app_dir:
            finetunes = os.path.join(app_dir, "finetunes")
            checkpoints = os.path.join(app_dir, "ckpts")
            os.makedirs(finetunes)
            os.makedirs(checkpoints)
            weight_path = os.path.join(checkpoints, "flux1.safetensors")
            _write_safetensors(weight_path, FLUX1_SHAPES)
            definition_path = os.path.join(finetunes, "bad.json")
            with open(definition_path, "w", encoding="utf-8") as handle:
                json.dump(
                    self._definition(
                        architecture="flux2_dev",
                        base_model="Flux.1 D",
                        filename="flux1.safetensors",
                    ),
                    handle,
                )

            changes = compatibility.quarantine_incompatible_checkpoint_definitions(
                app_dir
            )
            self.assertEqual(len(changes), 1)
            self.assertFalse(changes[0]["compatible"])
            self.assertTrue(changes[0]["applied"])
            with open(definition_path, "r", encoding="utf-8") as handle:
                quarantined = json.load(handle)["model"]
            self.assertFalse(quarantined["visible"])
            self.assertEqual(
                quarantined["civitai"]["compatibility_status"], "blocked"
            )
            self.assertIn("maestro_checkpoint_quarantine", quarantined)
            self.assertTrue(os.path.isfile(weight_path))

    def test_valid_definition_is_left_alone_and_old_marker_can_restore(self):
        with tempfile.TemporaryDirectory() as app_dir:
            finetunes = os.path.join(app_dir, "finetunes")
            checkpoints = os.path.join(app_dir, "ckpts")
            os.makedirs(finetunes)
            os.makedirs(checkpoints)
            weight_path = os.path.join(checkpoints, "flux1.safetensors")
            _write_safetensors(weight_path, FLUX1_SHAPES)
            definition = self._definition(
                architecture="flux",
                base_model="Flux.1 D",
                filename="flux1.safetensors",
                visible=False,
            )
            definition["model"]["maestro_checkpoint_quarantine"] = {
                "previous_visible": True,
                "reason": "old block",
            }
            definition["model"]["civitai"]["compatibility_status"] = "blocked"
            definition_path = os.path.join(finetunes, "valid.json")
            with open(definition_path, "w", encoding="utf-8") as handle:
                json.dump(definition, handle)

            changes = compatibility.quarantine_incompatible_checkpoint_definitions(
                app_dir
            )
            self.assertEqual(len(changes), 1)
            self.assertTrue(changes[0]["compatible"])
            self.assertTrue(changes[0]["applied"])
            with open(definition_path, "r", encoding="utf-8") as handle:
                restored = json.load(handle)["model"]
            self.assertTrue(restored["visible"])
            self.assertNotIn("maestro_checkpoint_quarantine", restored)
            self.assertNotIn(
                "compatibility_status", restored["civitai"]
            )

    def test_existing_custom_format_is_preserved_when_metadata_mapping_is_valid(self):
        with tempfile.TemporaryDirectory() as app_dir:
            finetunes = os.path.join(app_dir, "finetunes")
            checkpoints = os.path.join(app_dir, "ckpts")
            os.makedirs(finetunes)
            os.makedirs(checkpoints)
            with open(
                os.path.join(checkpoints, "legacy.gguf"), "wb"
            ) as handle:
                handle.write(b"GGUF")
            definition_path = os.path.join(finetunes, "legacy.json")
            with open(definition_path, "w", encoding="utf-8") as handle:
                json.dump(
                    self._definition(
                        architecture="flux",
                        base_model="Flux.1 D",
                        filename="legacy.gguf",
                    ),
                    handle,
                )

            changes = compatibility.quarantine_incompatible_checkpoint_definitions(
                app_dir
            )
            self.assertEqual(changes, [])
            with open(definition_path, "r", encoding="utf-8") as handle:
                model = json.load(handle)["model"]
            self.assertTrue(model["visible"])

    def test_quarantine_marker_is_not_removed_when_weight_is_missing(self):
        with tempfile.TemporaryDirectory() as app_dir:
            finetunes = os.path.join(app_dir, "finetunes")
            os.makedirs(finetunes)
            os.makedirs(os.path.join(app_dir, "ckpts"))
            definition = self._definition(
                architecture="flux",
                base_model="Flux.1 D",
                filename="missing.safetensors",
                visible=False,
            )
            definition["model"]["maestro_checkpoint_quarantine"] = {
                "previous_visible": True,
                "reason": "awaiting revalidation",
            }
            definition_path = os.path.join(finetunes, "missing.json")
            with open(definition_path, "w", encoding="utf-8") as handle:
                json.dump(definition, handle)

            changes = compatibility.quarantine_incompatible_checkpoint_definitions(
                app_dir
            )
            self.assertEqual(changes, [])
            with open(definition_path, "r", encoding="utf-8") as handle:
                model = json.load(handle)["model"]
            self.assertFalse(model["visible"])
            self.assertIn("maestro_checkpoint_quarantine", model)


if __name__ == "__main__":
    unittest.main(verbosity=2)
