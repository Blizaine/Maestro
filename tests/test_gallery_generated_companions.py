"""Regression coverage for generated image companions in workspace actions."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import traceback
import unittest
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "app" / "launch.py"
sys.path.insert(0, str(ROOT / "app"))

from services.workspace_paths import (  # noqa: E402
    WorkspaceNameError,
    join_workspace_name,
    split_workspace_name,
)


class RouteError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class _Request:
    def __init__(self, body):
        self.body = body

    async def json(self):
        return self.body


def _function_nodes(names):
    tree = ast.parse(LAUNCH.read_text(encoding="utf-8"), filename=str(LAUNCH))
    return {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names
    }


def _compile_functions(namespace, names):
    nodes = _function_nodes(names)
    if set(nodes) != set(names):
        raise AssertionError(f"Missing launch functions: {set(names) - set(nodes)}")
    for node in nodes.values():
        node.decorator_list = []
        node.returns = None
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            arg.annotation = None
    module = ast.Module(body=list(nodes.values()), type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(LAUNCH), "exec"), namespace)


class GeneratedImageCompanionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="gallery-companions-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.target = self.root / "target"
        self.source.mkdir()
        self.target.mkdir()
        self.favorites = set()
        self.saved_favorites = []
        self.namespace = {
            "json": json,
            "os": os,
            "shutil": shutil,
            "threading": threading,
            "time": time,
            "traceback": traceback,
            "HTTPException": RouteError,
            "WorkspaceNameError": WorkspaceNameError,
            "join_workspace_name": join_workspace_name,
            "split_workspace_name": split_workspace_name,
            "_gallery_directory": lambda workspace="", **_kwargs: str(self.source),
            "_workspace_dir": lambda workspace=None: str(self.target),
            "_get_active_workspace": lambda: "source",
            "_load_favorites": lambda _workspace=None: self.favorites,
            "_save_favorites": lambda favorites, _workspace=None: self.saved_favorites.append(set(favorites)),
        }
        _compile_functions(self.namespace, {
            "_safe_join",
            "_workspace_name_or_400",
            "_generated_image_companion_names",
            "_trusted_image_companion_names",
            "_copy_output_file_exclusive",
            "_stage_generated_image_companion",
            "_cleanup_staged_companions",
            "move_output",
            "delete_output",
        })

    def _write(self, directory, name, content=b"file"):
        path = directory / name
        path.write_bytes(content)
        return path

    def _metadata(self, model_type, image_review=None):
        details = {"image_review": image_review} if image_review is not None else {}
        self._write(self.source, "poster.meta.json", json.dumps({
            "params": {"model_type": model_type},
            "model_details": details,
        }).encode("utf-8"))

    def test_known_generated_names_are_basename_only_and_image_scoped(self):
        names = self.namespace["_generated_image_companion_names"]
        self.assertEqual(names("poster.png"), ("poster_critique.txt", "poster.lingbot.zip"))
        self.assertEqual(names("poster.JPEG"), ("poster_critique.txt", "poster.lingbot.zip"))
        self.assertEqual(names("clip.mp4"), ())
        self.assertEqual(names("../poster.png"), ())
        self.assertEqual(names(r"..\poster.png"), ())

    def test_move_moves_only_metadata_associated_companion(self):
        self._write(self.source, "poster.png", b"image")
        self._write(self.source, "poster_critique.txt", b"review")
        self._write(self.source, "poster.lingbot.zip", b"unrelated archive")
        self._metadata("sensenova_u1_6_8b_mot", "poster_critique.txt")

        result = asyncio_run(self.namespace["move_output"](
            "poster.png", _Request({"workspace": "target"}), workspace="source"
        ))

        self.assertEqual(result, {"moved": "poster.png", "to": "target"})
        for name in ("poster.png", "poster_critique.txt", "poster.meta.json"):
            self.assertTrue((self.target / name).is_file(), name)
            self.assertFalse((self.source / name).exists(), name)
        self.assertTrue((self.source / "poster.lingbot.zip").is_file())
        self.assertFalse((self.target / "poster.lingbot.zip").exists())

    def test_lingbot_archive_moves_only_for_lingbot_metadata(self):
        self._write(self.source, "poster.png", b"image")
        self._write(self.source, "poster_critique.txt", b"unrelated review")
        self._write(self.source, "poster.lingbot.zip", b"archive")
        self._metadata("lingbot_map2")

        asyncio_run(self.namespace["move_output"](
            "poster.png", _Request({"workspace": "target"}), workspace="source"
        ))

        self.assertTrue((self.target / "poster.lingbot.zip").is_file())
        self.assertFalse((self.source / "poster.lingbot.zip").exists())
        self.assertTrue((self.source / "poster_critique.txt").is_file())
        self.assertFalse((self.target / "poster_critique.txt").exists())

    def test_companion_collision_is_reported_before_primary_moves(self):
        self._write(self.source, "poster.png", b"image")
        self._write(self.source, "poster_critique.txt", b"source review")
        self._write(self.target, "poster_critique.txt", b"target review")
        self._metadata("sensenova_u1_6_8b_mot", "poster_critique.txt")

        with self.assertRaises(RouteError) as raised:
            asyncio_run(self.namespace["move_output"](
                "poster.png", _Request({"workspace": "target"}), workspace="source"
            ))

        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual((self.source / "poster.png").read_bytes(), b"image")
        self.assertEqual((self.source / "poster_critique.txt").read_bytes(), b"source review")
        self.assertEqual((self.target / "poster_critique.txt").read_bytes(), b"target review")
        self.assertFalse((self.target / "poster.png").exists())

    def test_staging_failure_cleans_prior_stages_and_preserves_sources(self):
        self._write(self.source, "poster.png", b"image")
        self._write(self.source, "poster_critique.txt", b"review")
        self._write(self.source, "poster.lingbot.zip", b"archive")
        self._metadata("sensenova_u1_6_8b_mot", "poster_critique.txt")
        self.namespace["_trusted_image_companion_names"] = lambda _directory, _name: (
            "poster_critique.txt", "poster.lingbot.zip",
        )
        original_stage = self.namespace["_stage_generated_image_companion"]
        attempts = 0

        def fail_on_second_stage(source, destination):
            nonlocal attempts
            attempts += 1
            if attempts == 2:
                raise OSError("injected companion staging failure")
            original_stage(source, destination)

        self.namespace["_stage_generated_image_companion"] = fail_on_second_stage
        with self.assertRaises(RouteError) as raised:
            asyncio_run(self.namespace["move_output"](
                "poster.png", _Request({"workspace": "target"}), workspace="source"
            ))

        self.assertEqual(raised.exception.status_code, 500)
        for name, content in (
            ("poster.png", b"image"),
            ("poster_critique.txt", b"review"),
            ("poster.lingbot.zip", b"archive"),
        ):
            self.assertEqual((self.source / name).read_bytes(), content)
            self.assertFalse((self.target / name).exists(), name)

    def test_primary_move_failure_removes_staged_copy_but_keeps_original_companion(self):
        self._write(self.source, "poster.png", b"image")
        self._write(self.source, "poster_critique.txt", b"review")
        self._metadata("sensenova_u1_6_8b_mot", "poster_critique.txt")

        def stage_copy(source, destination):
            self.namespace["_copy_output_file_exclusive"](source, destination)

        self.namespace["_stage_generated_image_companion"] = stage_copy
        with patch("shutil.move", side_effect=OSError("injected primary move failure")):
            with self.assertRaises(RouteError) as raised:
                asyncio_run(self.namespace["move_output"](
                    "poster.png", _Request({"workspace": "target"}), workspace="source"
                ))

        self.assertEqual(raised.exception.status_code, 500)
        self.assertEqual((self.source / "poster.png").read_bytes(), b"image")
        self.assertEqual((self.source / "poster_critique.txt").read_bytes(), b"review")
        self.assertFalse((self.target / "poster.png").exists())
        self.assertFalse((self.target / "poster_critique.txt").exists())

    def test_delete_removes_only_metadata_associated_companion(self):
        primary = self._write(self.source, "poster.png", b"image")
        critique = self._write(self.source, "poster_critique.txt", b"review")
        lingbot = self._write(self.source, "poster.lingbot.zip", b"unrelated archive")
        metadata = self._write(self.source, "poster.meta.json", json.dumps({
            "params": {"model_type": "sensenova_u1_6_8b_mot"},
            "model_details": {"image_review": "poster_critique.txt"},
        }).encode("utf-8"))
        deleted = []

        def safe_delete(path):
            deleted.append(os.path.realpath(path))
            os.remove(path)
            return {"deleted": True}

        with patch("services.win_safe_files.safe_delete", side_effect=safe_delete), patch(
            "services.search_index.get_search_index",
            return_value=SimpleNamespace(remove_file=lambda _name: None),
        ):
            result = self.namespace["delete_output"]("poster.png", workspace="source")

        self.assertEqual(result, {"deleted": "poster.png"})
        self.assertCountEqual(deleted, [str(primary), str(critique)])
        self.assertFalse(primary.exists())
        self.assertFalse(critique.exists())
        self.assertTrue(lingbot.exists())
        self.assertFalse(metadata.exists())


def asyncio_run(awaitable):
    import asyncio

    return asyncio.run(awaitable)
