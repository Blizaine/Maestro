"""Small tensor checks for the FLUX.2 and HiDream compile fixes."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


MODELS = Path(__file__).resolve().parents[1] / "app" / "models"


def _load(relative, names, **env):
    # Avoid initializing the model registry, downloads and optional GPU packages.
    path = MODELS / relative
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(functions) == len(names)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), env)
    return env


@pytest.mark.parametrize("family", ["flux2_dev", "pi_flux2", "flux2_klein_9b"])
def test_only_nvfp4_disables_tracing(family):
    query = _load("flux/flux_handler.py", {"query_model_def"},
                  build_hf_url=lambda *parts: "/".join(parts))["query_model_def"]
    assert query(family, {"URLs": ["a_NVFP4.safetensors"]})["compile"] is False
    assert query(family, {"name": "NVFP4"})["compile"] is False
    assert "compile" not in query(family, {"name": "FP8"})


def test_flux_mixed_precision_state_preserves_only_packed_scales():
    torch = pytest.importorskip("torch")
    dtype = torch.float8_e4m3fn
    convert = SimpleNamespace(convert_state_dict=lambda sd: dict(sd))
    preprocess = _load("flux/util.py", {"preprocess_flux_state_dict"}, torch=torch,
                       _FP8_DTYPES=(dtype,), convert_diffusers_to_flux=convert)["preprocess_flux_state_dict"]
    scale = torch.tensor([0.5]).to(dtype)
    packed = torch.tensor([[0x3A, 0xA3]], dtype=torch.uint8)
    result = preprocess({"joint.weight": packed, "joint.weight_scale": scale,
                         "joint.sub.weight": scale, "dense.weight": scale})
    assert result["joint.weight"] is packed
    assert result["joint.weight_scale"] is scale
    for key in ("joint.sub.weight", "dense.weight"):
        assert result[key].dtype == torch.bfloat16
        assert result[key].item() == 0.5


def test_hidream_variable_prefix_compiles_without_clearing_shared_cache():
    torch = pytest.importorskip("torch")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    def attention(qkv, **kwargs):
        return qkv[0] + (1 if kwargs["causal"] else 2)

    fn = _load("hidream/qwen3_vl_transformers.py", {"_static_ar_prefix_len", "_pay_attention_token_types"},
               torch=torch, pay_attention=attention)["_pay_attention_token_types"]
    assert getattr(fn, "_torchdynamo_disable", False)

    @torch.compile(backend="eager")
    def forward(q, types):
        return fn([q.clone(), q.clone(), q.clone()], types, 1.0)

    q = torch.zeros((1, 8, 1, 4), device=device)
    for length in (3, 5, 0, 8, 3):
        types = (torch.arange(8, device=device) >= length).long()
        result = forward(q, types)
        torch.testing.assert_close(result[0, :, 0, 0], types.float() + 1)
    source = (MODELS / "hidream/hidream_handler.py").read_text(encoding="utf-8")
    assert "torch._dynamo.reset()" in source
    assert "rmtree(" not in source
