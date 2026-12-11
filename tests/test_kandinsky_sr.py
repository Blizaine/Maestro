"""Exercise the Kandinsky tool routes without a GPU or model downloads."""

import ast
import asyncio
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
from services import kandinsky_sr


@pytest.fixture
def tool_routes():
    launched = []

    class Thread:
        def __init__(self, *, target, args, daemon):
            self.args = args

        def start(self):
            launched.extend(self.args)

    namespace = {
        "Request": object, "HTTPException": HTTPException, "time": SimpleNamespace(time=lambda: 100),
        "uuid": uuid, "os": __import__("os"), "threading": SimpleNamespace(Thread=Thread),
        "wgp": SimpleNamespace(has_image_file_extension=lambda path: path.endswith(".png")),
        "_existing_editor_operation_job": lambda *args, **kwargs: None,
        "_pop_editor_submission": lambda *args, **kwargs: None,
        "_get_active_workspace": lambda: "Default",
        "_workspace_dir": lambda workspace: workspace,
        "_resolve_tool_clip_path": lambda path, _workspace: path,
        "_run_media_flow": lambda _job: None,
        "_jobs": {},
    }
    tree = ast.parse((APP / "launch.py").read_text(encoding="utf-8"))
    names = {"_enqueue_media_flow", "tools_upscale"}
    functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                 and node.name in names]
    for node in functions:
        node.decorator_list.clear()
    exec(compile(ast.Module(body=functions, type_ignores=[]), "launch.py", "exec"), namespace)
    return namespace, launched


def test_studio_upscale_forwards_image_creativity(tool_routes):
    routes, launched = tool_routes

    class Request:
        async def json(self):
            return {
                "media_path": "photo.png", "method": "kandinsky_image_4x",
                "custom_settings": {"kandinsky_creativity": 7},
            }

    response = asyncio.run(routes["tools_upscale"](Request()))
    assert launched == [response["job_id"]]
    params = routes["_jobs"][response["job_id"]]["params"]
    assert params["kandinsky_creativity"] == 7
    assert params["media_type"] == "image"
    assert params["spatial_upsampling"] == "kandinsky_image_4x"


def test_batch_upscale_routes_and_validates_all_files(tool_routes):
    routes, launched = tool_routes
    enqueue = routes["_enqueue_media_flow"]
    with pytest.raises(HTTPException, match="requires a video") as error:
        enqueue({"files": ["clip.mp4", "photo.png"], "spatial_upsampling": "kandinsky_video_2.25x"})
    assert error.value.status_code == 400
    assert not routes["_jobs"] and not launched

    response = enqueue({"files": ["clip.mp4"], "spatial_upsampling": "kandinsky_video_2.25x"})
    params = routes["_jobs"][response["job_id"]]["params"]
    assert params["media_type"] == "video"
    assert params["spatial_upsampling"] == "kandinsky_video_2.25x"
    assert launched == response["job_ids"]


@pytest.mark.parametrize("value", [-1, 9, True, 4.5, "4", None])
def test_creativity_requires_a_calibrated_integer(value):
    with pytest.raises(ValueError, match="integer from 0 to 8"):
        kandinsky_sr.normalize_options(
            "kandinsky_image_2x", "", image=True, options={"kandinsky_creativity": value},
        )


def test_options_keep_model_specific_defaults():
    assert kandinsky_sr.normalize_options("kandinsky_image_2x", "", image=True) == {"kandinsky_creativity": 4}
    assert kandinsky_sr.normalize_options("kandinsky_video_4x", "", image=False) == {}
    with pytest.raises(ValueError, match="before applying frame interpolation"):
        kandinsky_sr.normalize_options("kandinsky_video_4x", "rife2", image=False)


def test_worker_progress_uses_the_job_callback(tmp_path):
    events = []
    command = [
        sys.executable, "-c",
        "import json; print('MAESTRO_KANDINSKY ' + json.dumps(dict(phase='Upscaling', step=1, total=3)))",
    ]
    kandinsky_sr._run(
        command, env=kandinsky_sr._process_environment(tmp_path),
        progress=lambda *arguments: events.append(arguments), description="Fake worker",
    )
    assert events == [("Upscaling", 1, 3)]
