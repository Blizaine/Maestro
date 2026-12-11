from pathlib import Path
import sys
import json

APP = Path(__file__).resolve().parents[1] / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from models.abot_world.iris_handler import MODEL, UMT5_TOKENIZER_FILES, family_handler


def test_lora_directory_uses_maestro_handler_contract(tmp_path):
    assert family_handler.get_lora_dir(MODEL, None, str(tmp_path)) == str(tmp_path / MODEL)
    assert family_handler.get_lora_dir(MODEL) == str(Path("loras") / MODEL)


def test_handler_marks_iris_as_world_model():
    definition = family_handler.query_model_def(MODEL, {})
    assert definition["world_model"] is True
    assert definition["runtime_custom_settings"] == ["world_output"]


def test_download_manifest_lists_all_umt5_tokenizer_assets():
    files = family_handler.query_model_files([], MODEL, {})

    assert files[0]["fileList"] == [list(UMT5_TOKENIZER_FILES)]


def test_iris_default_uses_a_pinned_named_official_checkpoint():
    definition = json.loads((APP / "defaults" / f"{MODEL}.json").read_text(encoding="utf-8"))["model"]
    filename = "abot_world_iris_5b_bf16.safetensors"
    source = definition["download_sources"][filename]
    assert definition["URLs"] == [filename]
    assert source["url"].endswith("/d2a58150d2362d36bbbe30093a6120e688707280/diffusion_pytorch_model.safetensors")
    assert source["size_bytes"] == 10540744264
    assert source["sha256"] == "b703b8413cb973a456211258c85f706b8d2e63b41ed86cb6fd11f3aed2079f97"
