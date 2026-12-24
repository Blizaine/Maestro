"""Model deletion preview/acknowledgement tests without importing the live app."""

import ast
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "app" / "launch.py"
sys.path.insert(0, str(ROOT / "app"))


class _HTTPException(Exception):
    def __init__(self, status_code, detail):
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


class _JSONResponse:
    def __init__(self, content, status_code):
        self.content = content
        self.status_code = status_code


class _Locator:
    def __init__(self, primary, linked=None):
        self.roots = [str(primary)] + ([str(linked)] if linked else [])
        self.primary = Path(primary)
        self.linked = Path(linked) if linked else None

    def get_checkpoints_paths(self):
        return self.roots

    def is_protected_path(self, path):
        if self.linked is None:
            return False
        try:
            Path(path).resolve().relative_to(self.linked.resolve())
            return True
        except ValueError:
            return False

    def locate_file(self, filename, error_if_none=False):
        candidate_name = str(filename).rsplit("/", 1)[-1]
        if os.path.isabs(str(filename)):
            candidates = [Path(filename)]
        else:
            candidates = [Path(root) / candidate_name for root in self.roots]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
        return None


def _compile_launch_helpers(models, locator):
    wanted = {
        "_variant_group_filenames",
        "_model_weight_groups",
        "_model_actual_file",
        "_model_path_is_safe",
        "_model_owned_actual_files",
        "_model_dependency_groups",
        "_model_delete_preview",
        "delete_model",
    }
    tree = ast.parse(LAUNCH.read_text(encoding="utf-8"), filename=str(LAUNCH))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            node.decorator_list = []
            selected.append(node)
        elif isinstance(node, ast.AsyncFunctionDef) and node.name in wanted:
            node.decorator_list = []
            selected.append(node)

    class _Wgp:
        displayed_model_types = list(models)
        models_def = models
        fl = locator

        @staticmethod
        def get_model_def(model_type):
            return models.get(model_type)

        @staticmethod
        def get_model_recursive_prop(model_type, prop, return_list=False):
            definition = models.get(model_type) or {}
            raw = definition.get(prop)
            if isinstance(raw, str):
                raw = (models.get(raw) or {}).get(prop, [])
            return raw or []

    namespace = {
        "os": os,
        "hashlib": hashlib,
        "json": json,
        "wgp": _Wgp(),
        "_ACE_MUSIC_MODEL": "ace_music_v1_flash",
        "HTTPException": _HTTPException,
        "JSONResponse": _JSONResponse,
        "Request": object,
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), str(LAUNCH), "exec"), namespace)
    namespace["_check_model_downloaded"] = lambda model_type: (
        bool(namespace["_model_dependency_groups"](model_type))
        and all(namespace["_model_dependency_groups"](model_type))
    )
    return namespace


class _Request:
    def __init__(self, body=None):
        self.body = body or {}

    async def json(self):
        return self.body


@pytest.fixture
def model_case(tmp_path):
    primary = tmp_path / "primary"
    linked = tmp_path / "linked"
    primary.mkdir()
    linked.mkdir()
    shared = primary / "shared.safetensors"
    shared.write_bytes(b"shared checkpoint")
    extra = primary / "child-extra.safetensors"
    extra.write_bytes(b"child adapter")
    models = {
        "base": {"name": "Shared Base", "URLs": ["https://models.invalid/shared.safetensors"]},
        "child": {
            "name": "Child Workflow",
            "URLs": "base",
            "modules": [["https://models.invalid/child-extra.safetensors"]],
        },
    }
    locator = _Locator(primary, linked)
    namespace = _compile_launch_helpers(models, locator)
    return SimpleNamespace(primary=primary, linked=linked, shared=shared, extra=extra, models=models, locator=locator, ns=namespace)


def test_krea_derived_mode_has_no_owned_files_but_depends_on_checkpoint(model_case):
    model_case.models["edit"] = {
        "name": "Identity Edit",
        "URLs": "base",
        "krea_identity_variant": {"adapter_version": "v2_r128"},
    }
    preview = model_case.ns["_model_delete_preview"]("edit")
    assert preview["can_delete"] is False
    assert preview["files"] == [] and preview["deletable_bytes"] == 0
    denied = asyncio.run(model_case.ns["delete_model"]("edit", _Request({
        "acknowledge_shared": True,
        "preview_token": preview["preview_token"],
    })))
    assert denied.status_code == 409
    base_preview = model_case.ns["_model_delete_preview"]("base")
    assert {item["model_type"] for item in base_preview["affected_models"]} == {"child", "edit"}
    assert asyncio.run(model_case.ns["delete_model"]("base", _Request())).status_code == 409
    assert model_case.shared.is_file() and model_case.extra.is_file()


def test_malformed_shared_acknowledgement_is_rejected(model_case):
    with pytest.raises(_HTTPException) as error:
        asyncio.run(model_case.ns["delete_model"]("base", _Request({"expected_affected_models": None})))
    assert error.value.status_code == 400
    assert model_case.shared.is_file()


def test_shared_checkpoint_requires_ack_and_current_preview(model_case):
    preview = model_case.ns["_model_delete_preview"]("base")
    assert preview["deletable_bytes"] == model_case.shared.stat().st_size
    assert [item["name"] for item in preview["affected_models"]] == ["Child Workflow"]
    assert preview["affected_models"][0]["shared_bytes"] == model_case.shared.stat().st_size

    route = model_case.ns["delete_model"]
    unconfirmed = asyncio.run(route("base", _Request()))
    assert isinstance(unconfirmed, _JSONResponse)
    assert unconfirmed.status_code == 409
    assert model_case.shared.exists(), "unacknowledged shared file remains untouched"

    stale = asyncio.run(route("base", _Request({
        "acknowledge_shared": True,
        "expected_affected_models": ["child"],
        "preview_token": "stale-preview",
    })))
    assert isinstance(stale, _JSONResponse)
    assert stale.status_code == 409
    assert model_case.shared.exists(), "stale confirmation remains untouched"

    result = asyncio.run(route("base", _Request({
        "acknowledge_shared": True,
        "expected_affected_models": ["child"],
        "preview_token": preview["preview_token"],
    })))
    assert result["deleted"] == ["shared.safetensors"]
    assert result["affected_models"] == ["child"]
    assert not model_case.shared.exists()
    assert model_case.extra.exists(), "child-owned file is not removed with the shared base"


def test_missing_required_group_is_not_reported_as_a_broken_dependent(model_case):
    model_case.extra.unlink()
    preview = model_case.ns["_model_delete_preview"]("base")
    assert preview["affected_models"] == [], "the already-incomplete child does not appear as a new impact"
    result = asyncio.run(model_case.ns["delete_model"]("base", _Request()))
    assert result["deleted"] == ["shared.safetensors"]


def test_linked_checkpoint_is_reported_but_never_deleted(tmp_path):
    linked = tmp_path / "linked" / "ckpts"
    linked.mkdir(parents=True)
    checkpoint = linked / "shared.safetensors"
    checkpoint.write_bytes(b"linked read only")
    models = {"base": {"name": "Shared Base", "URLs": ["https://models.invalid/shared.safetensors"]}}
    ns = _compile_launch_helpers(models, _Locator(tmp_path / "primary", linked))

    preview = ns["_model_delete_preview"]("base")
    assert preview["deletable_bytes"] == 0
    assert preview["skipped_linked"] == ["shared.safetensors"]
    result = asyncio.run(ns["delete_model"]("base", _Request()))
    assert result["deleted"] == []
    assert checkpoint.read_bytes() == b"linked read only"


def test_file_link_counts_as_read_only_and_warns_before_deleting_its_target(tmp_path):
    primary = tmp_path / "primary"
    primary.mkdir()
    base = primary / "base.safetensors"
    base.write_bytes(b"shared local data")
    alias = primary / "renamed.safetensors"
    try:
        alias.symlink_to(base)
    except OSError as exc:
        pytest.skip(f"File symlinks unavailable in this test environment: {exc}")
    models = {
        "alias": {"name": "Alias", "URLs": ["https://example.invalid/renamed.safetensors"]},
        "base": {"name": "Base", "URLs": ["https://example.invalid/base.safetensors"]},
    }
    ns = _compile_launch_helpers(models, _Locator(primary))
    files = ns["_model_owned_actual_files"]("alias")
    assert files[0]["linked"] and files[0]["size_bytes"] == base.stat().st_size
    assert ns["_model_delete_preview"]("alias")["skipped_linked"] == [alias.name]
    assert asyncio.run(ns["delete_model"]("alias", _Request()))["deleted"] == []
    preview = ns["_model_delete_preview"]("base")
    assert [m["model_type"] for m in preview["affected_models"]] == ["alias"]
    assert asyncio.run(ns["delete_model"]("base", _Request())).status_code == 409
    assert alias.is_symlink() and base.exists()


def test_linked_duplicate_satisfies_dependency_after_primary_delete(tmp_path):
    primary = tmp_path / "primary"
    linked = tmp_path / "linked"
    primary.mkdir()
    linked.mkdir()
    (primary / "shared.safetensors").write_bytes(b"primary copy")
    (linked / "shared.safetensors").write_bytes(b"linked copy")
    models = {
        "base": {"name": "Shared Base", "URLs": ["https://models.invalid/shared.safetensors"]},
        "child": {"name": "Child Workflow", "URLs": "base"},
    }
    ns = _compile_launch_helpers(models, _Locator(primary, linked))

    preview = ns["_model_delete_preview"]("base")
    assert preview["affected_models"] == []
    assert preview["deletable_bytes"] == len(b"primary copy")
    result = asyncio.run(ns["delete_model"]("base", _Request({"preview_token": preview["preview_token"]})))
    assert result["deleted"] == ["shared.safetensors"]
    assert not (primary / "shared.safetensors").exists()
    assert (linked / "shared.safetensors").exists()


def test_compatible_model_alias_is_resolved_as_the_shared_actual_file(tmp_path):
    primary = tmp_path / "primary"
    primary.mkdir()
    alternate = primary / "shared-int8.safetensors"
    alternate.write_bytes(b"compatible alias")
    compatibility = {"canonical.safetensors": ["shared-int8.safetensors"]}
    models = {
        "base": {
            "name": "Shared Base",
            "URLs": ["https://models.invalid/canonical.safetensors"],
            "compatible_model_paths": compatibility,
        },
        "child": {
            "name": "Child Workflow",
            "URLs": "base",
            "compatible_model_paths": compatibility,
        },
    }
    ns = _compile_launch_helpers(models, _Locator(primary))

    preview = ns["_model_delete_preview"]("base")
    assert [item["filename"] for item in preview["files"]] == ["shared-int8.safetensors"]
    assert [item["model_type"] for item in preview["affected_models"]] == ["child"]
    assert alternate.exists(), "the variant alias remains until the shared dependency is acknowledged"


def test_parent_directory_reparse_point_blocks_ideogram_deletion(tmp_path, monkeypatch):
    primary = tmp_path / "primary"
    primary.mkdir()
    bundle_root = primary / "ideogram46" / "ideogram46_dev_fp8"
    parent = bundle_root / "transformer"
    checkpoint = parent / "fp8.safetensors"
    parent.mkdir(parents=True)
    checkpoint.write_bytes(b"transformer")

    fake_bundle = SimpleNamespace(
        bundle_asset_paths=lambda root=None, *, int8=False, owned_only=False: (checkpoint,),
        get_bundle_path=lambda: bundle_root,
    )
    monkeypatch.setitem(sys.modules, "models.ideogram46.bundle", fake_bundle)
    models = {"ideo_fp8": {"name": "Ideogram FP8", "ideogram46": True}}
    ns = _compile_launch_helpers(models, _Locator(primary))
    original_islink = os.path.islink
    monkeypatch.setattr(os.path, "islink", lambda path: Path(path) == parent or original_islink(path))

    preview = ns["_model_delete_preview"]("ideo_fp8")
    assert preview["files"] == [], "a file below a reparse point is not deletable"
    result = asyncio.run(ns["delete_model"]("ideo_fp8", _Request()))
    assert result["deleted"] == []
    assert checkpoint.read_bytes() == b"transformer"


def test_ideogram_variants_keep_shared_encoder_when_other_variant_is_installed(tmp_path, monkeypatch):
    primary = tmp_path / "primary"
    primary.mkdir()
    bundle_root = primary / "ideogram46" / "ideogram46_dev_fp8"
    common = bundle_root / "text_encoder" / "model.safetensors"
    fp8 = bundle_root / "transformer" / "fp8.safetensors"
    int8 = bundle_root / "Ideogram4_6_Transformer_int8_convrot.safetensors"
    int8_file = int8
    for path in (common, fp8, int8):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path.name.encode())

    def bundle_asset_paths(root=None, *, int8=False, owned_only=False):
        checkpoint, alternate = (int8_file, fp8) if int8 else (fp8, int8_file)
        shared = [] if owned_only and alternate.is_file() else [common]
        return tuple([*shared, checkpoint])

    fake_bundle = SimpleNamespace(
        bundle_asset_paths=bundle_asset_paths,
        get_bundle_path=lambda: bundle_root,
    )
    monkeypatch.setitem(sys.modules, "models.ideogram46.bundle", fake_bundle)
    models = {
        "ideo_fp8": {"name": "Ideogram FP8", "ideogram46": True},
        "ideo_int8": {"name": "Ideogram INT8", "ideogram46": True, "ideogram46_int8": True},
    }
    ns = _compile_launch_helpers(models, _Locator(primary))

    fp8_preview = ns["_model_delete_preview"]("ideo_fp8")
    int8_preview = ns["_model_delete_preview"]("ideo_int8")
    assert {item["filename"] for item in fp8_preview["files"]} == {"transformer/fp8.safetensors"}
    assert {item["filename"] for item in int8_preview["files"]} == {"Ideogram4_6_Transformer_int8_convrot.safetensors"}
    assert common.exists(), "shared text encoder stays available to the sibling variant"
