"""CPU-only contracts for native Ideogram 4 LoRA loading through MMGP."""

import functools
import gc
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import save_file


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import mmgp.offload as offload_api  # noqa: E402
from mmgp.offload import offload as MmgpOffload  # noqa: E402
from mmgp.offload import _mm_lora_linear_forward  # noqa: E402
from models.ideogram4.ideogram4_handler import MODEL_TYPE, family_handler  # noqa: E402
from models.ideogram4.modeling_ideogram4 import (  # noqa: E402
    Ideogram4Config,
    Ideogram4Transformer,
    get_linear_split_map,
)
from models.ideogram4.constants import LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR  # noqa: E402


@contextmanager
def _unload_loras_on_exit(*models):
    try:
        yield
    finally:
        for model in models:
            offload_api.unload_loras_from_model(model)
        gc.collect()


def _declare_mmgp_lora_slots(model, manager):
    """Set up MMGP's normal per-linear LoRA slots without GPU offloading."""
    model._loras_model_data = {}
    model._loras_model_shortcuts = {}
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        data = {}
        model._loras_model_data[module] = data
        model._loras_model_shortcuts[name] = data
        module._mm_lora_data = data
        module._mm_lora_model = model
        module._mm_lora_old_forward = module.forward
        module._mm_manager = manager
        module.forward = functools.partial(_mm_lora_linear_forward, module)


def _cpu_lora_copies(model):
    """Populate the CPU-side equivalent of MMGP's per-module GPU adapter cache."""
    for data in model._loras_model_data.values():
        if "0" in data:
            moved = list(data["0"])
            for slot in range(min(4, len(moved))):
                value = moved[slot]
                while isinstance(value, str):
                    module_name, source_slot = value.rsplit("#", 1)
                    value = model._loras_model_shortcuts[module_name]["0"][int(source_slot)]
                moved[slot] = value
            data["0_GPU"] = moved


def _resolve_lora_slot(model, module_name, slot, adapter="0"):
    value = model._loras_model_shortcuts[module_name][adapter][slot]
    while isinstance(value, str):
        source_name, source_slot = value.rsplit("#", 1)
        value = model._loras_model_shortcuts[source_name][adapter][int(source_slot)]
    return value


def _forward_inputs(config):
    return {
        "llm_features": torch.arange(config.llm_features_dim, dtype=torch.float32).reshape(1, 1, -1) / 10,
        "x": torch.arange(8, dtype=torch.float32).reshape(1, 2, config.in_channels) / 10,
        "t": torch.tensor([0.5]),
        "position_ids": torch.tensor([[[0, 0, 0], [0, 0, 1]]]),
        "segment_ids": torch.tensor([[0, 1]]),
        "indicator": torch.tensor([[LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR]]),
    }


def _run(model, inputs):
    with torch.inference_mode():
        return model(**{key: value.clone() for key, value in inputs.items()})


def test_public_civitai_version_3025161_peft_shapes_fit_native_ideogram_linears():
    config = Ideogram4Config(num_layers=1)
    with torch.device("meta"):
        model = Ideogram4Transformer(config)
    model.split_linear_modules_map = get_linear_split_map(config.emb_dim)
    manager = MmgpOffload.__new__(MmgpOffload)
    _declare_mmgp_lora_slots(model, manager)

    # Shapes and names mirror the public Civitai 3025161 SafeTensor header;
    # a single block suffices to check the full-size native projections.
    adapter = {
        "diffusion_model.layers.0.adaln_modulation.lora_A.weight": torch.zeros(16, 512),
        "diffusion_model.layers.0.adaln_modulation.lora_B.weight": torch.zeros(18432, 16),
        "diffusion_model.layers.0.attention.qkv.lora_A.weight": torch.zeros(16, 4608),
        "diffusion_model.layers.0.attention.qkv.lora_B.weight": torch.zeros(13824, 16),
        "diffusion_model.layers.0.feed_forward.w1.lora_A.weight": torch.zeros(16, 4608),
        "diffusion_model.layers.0.feed_forward.w1.lora_B.weight": torch.zeros(12288, 16),
    }
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        adapter_path = Path(directory) / "civitai_ideogram4_v3025161_header_fixture.safetensors"
        save_file(adapter, str(adapter_path))
        try:
            loaded = offload_api.load_loras_into_model(
                model,
                [str(adapter_path)],
                activate_all_loras=False,
                split_linear_modules_map=model.split_linear_modules_map,
            )
            assert loaded == [str(adapter_path)]
            assert model._loras_errors == []
            assert model.layers[0].adaln_modulation._mm_lora_data["0"][0].shape == (16, 512)
            assert model.layers[0].adaln_modulation._mm_lora_data["0"][1].shape == (18432, 16)
            for projection in ("q", "k", "v"):
                module_name = f"layers.0.attention.{projection}"
                assert _resolve_lora_slot(model, module_name, 0).shape == (16, 4608)
                assert model._loras_model_shortcuts[module_name]["0"][1].shape == (4608, 16)
            assert model.layers[0].feed_forward.w1._mm_lora_data["0"][0].shape == (16, 4608)
            assert model.layers[0].feed_forward.w1._mm_lora_data["0"][1].shape == (12288, 16)
        finally:
            offload_api.unload_loras_from_model(model)
            gc.collect()  # close the safetensors mmap before Windows removes the fixture


def test_civitai_peft_adapter_loads_splits_and_syncs_to_both_ideogram_branches():
    assert family_handler.query_model_def(MODEL_TYPE, {})["loras_disabled"] is False

    torch.manual_seed(7)
    config = Ideogram4Config(
        emb_dim=32,
        num_layers=1,
        num_heads=4,
        intermediate_size=48,
        adanln_dim=8,
        in_channels=4,
        llm_features_dim=12,
    )
    conditional = Ideogram4Transformer(config).eval()
    unconditional = Ideogram4Transformer(config).eval()
    split_map = get_linear_split_map(config.emb_dim)
    conditional.split_linear_modules_map = split_map
    unconditional.split_linear_modules_map = split_map

    # The public Civitai checkpoint uses PEFT keys under diffusion_model.*.
    # B is fused QKV output width; MMGP splits it to native q/k/v linears.
    generator = torch.Generator().manual_seed(123)
    rank = 2
    adapter = {
        "diffusion_model.layers.0.adaln_modulation.lora_A.weight": torch.randn(
            rank, config.adanln_dim, generator=generator
        ) * 0.05,
        "diffusion_model.layers.0.adaln_modulation.lora_B.weight": torch.randn(
            4 * config.emb_dim, rank, generator=generator
        ) * 0.05,
        "diffusion_model.layers.0.attention.qkv.lora_A.weight": torch.randn(
            rank, config.emb_dim, generator=generator
        ) * 0.05,
        "diffusion_model.layers.0.attention.qkv.lora_B.weight": torch.randn(
            3 * config.emb_dim, rank, generator=generator
        ) * 0.05,
        "diffusion_model.layers.0.feed_forward.w1.lora_A.weight": torch.randn(
            rank, config.emb_dim, generator=generator
        ) * 0.05,
        "diffusion_model.layers.0.feed_forward.w1.lora_B.weight": torch.randn(
            config.intermediate_size, rank, generator=generator
        ) * 0.05,
    }

    with tempfile.TemporaryDirectory(dir=ROOT) as directory, _unload_loras_on_exit(conditional, unconditional):
        adapter_path = Path(directory) / "civitai_ideogram4_peft_fixture.safetensors"
        save_file(adapter, str(adapter_path))

        # Baselines are computed before MMGP hooks so the test also verifies
        # that deactivation restores the unadapted forward result.
        inputs = _forward_inputs(config)
        conditional_base = _run(conditional, inputs)
        unconditional_base = _run(unconditional, inputs)

        manager = MmgpOffload.__new__(MmgpOffload)
        _declare_mmgp_lora_slots(conditional, manager)
        _declare_mmgp_lora_slots(unconditional, manager)

        loaded = offload_api.load_loras_into_model(
            conditional,
            [str(adapter_path)],
            activate_all_loras=False,
            split_linear_modules_map=conditional.split_linear_modules_map,
        )
        assert loaded == [str(adapter_path)]
        assert conditional._loras_errors == []

        # qkv is not a module in the native transformer. Its A matrix is
        # shared and its B matrix is split across q, k, and v.
        offload_api.activate_loras(conditional, ["0"], [1.0])
        offload_api.sync_models_loras(conditional, unconditional)
        _cpu_lora_copies(conditional)
        _cpu_lora_copies(unconditional)
        for projection in ("q", "k", "v"):
            data = conditional.layers[0].attention._modules[projection]._mm_lora_data["0_GPU"]
            assert data[0].shape == (rank, config.emb_dim)
            assert data[1].shape == (config.emb_dim, rank)
        del data

        conditional_active = _run(conditional, inputs)
        unconditional_active = _run(unconditional, inputs)
        assert not torch.allclose(conditional_active, conditional_base)
        assert not torch.allclose(unconditional_active, unconditional_base)

        # Explicit deactivation is respected on both synced branches.
        offload_api.activate_loras(conditional, [], [])
        offload_api.sync_models_loras(conditional, unconditional)
        torch.testing.assert_close(_run(conditional, inputs), conditional_base)
        torch.testing.assert_close(_run(unconditional, inputs), unconditional_base)

        # The same generic lifecycle can unload both branches cleanly.
        offload_api.unload_loras_from_model(conditional)
        offload_api.unload_loras_from_model(unconditional)
        assert not conditional._loras_active_adapters
        assert not unconditional._loras_active_adapters
