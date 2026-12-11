"""Editor endpoints for web clip previews and workspace imports."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, File, Header, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from services.editor_projects import EditorProjectError
from services.web_media_import import (
    ROUTE,
    SPOOL_LIMIT,
    ClipMode,
    WebClipBusy,
    WebClipError,
    WebClipExpired,
    WebClipLibrary,
    VideoResolution,
    _range_headers,
)
from services.web_media_source import RemoteMediaError, open_remote_media
from services.web_media_providers import PublicVideoError, TikTokEmbedOnlyError
from services.x_media import XMediaError
from services.youtube_media import YouTubeMediaError


class InspectWebClip(BaseModel):
    url: str = Field(min_length=1, max_length=8192)


class ImportWebClip(BaseModel):
    workspace: str = Field(min_length=1, max_length=128)
    start_time: float = Field(strict=True, allow_inf_nan=False)
    end_time: float = Field(strict=True, allow_inf_nan=False)
    mode: ClipMode
    resolution: VideoResolution = "source"


class CreateCharacterFromClip(BaseModel):
    clip_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=120)
    use_video_voice: bool = False


def _http_error(error: Exception) -> HTTPException:
    if isinstance(error, TikTokEmbedOnlyError):
        return HTTPException(400, detail=error.detail)
    if isinstance(error, WebClipExpired):
        return HTTPException(404, str(error))
    if isinstance(error, WebClipBusy):
        return HTTPException(429, str(error))
    if isinstance(error, (WebClipError, RemoteMediaError, YouTubeMediaError, XMediaError, PublicVideoError, EditorProjectError)):
        return HTTPException(400, str(error))
    if isinstance(error, ValueError):
        return HTTPException(400, "The link is invalid or the source could not be read.")
    return HTTPException(503, "Maestro could not read or write the clip. Check the workspace and try again.")


def create_web_media_router(
    save_root: Callable[[], str], *, library: WebClipLibrary | None = None,
) -> APIRouter:
    source_cache = Path(__file__).resolve().parents[1] / "settings" / "web-media" / "tools"
    clips = library or WebClipLibrary(source_cache)
    router = APIRouter(prefix=ROUTE)

    @router.post("")
    async def inspect_web_clip(body: InspectWebClip):
        try:
            return await asyncio.to_thread(clips.inspect, body.url)
        except (WebClipBusy, ValueError, OSError) as error:
            raise _http_error(error) from error

    @router.post("/upload")
    async def inspect_uploaded_clip(file: UploadFile = File(...)):
        try:
            if file.size is not None and file.size > SPOOL_LIMIT:
                raise WebClipError("The uploaded media file exceeds the temporary preview size limit.")
            await file.seek(0)
            return await asyncio.to_thread(clips.inspect_upload, file.filename, file.file)
        except (WebClipBusy, WebClipError, ValueError, OSError) as error:
            raise _http_error(error) from error
        finally:
            await file.close()

    @router.get("/{preview_id}/preview")
    async def preview_web_clip(
        preview_id: str,
        kind: Literal["video", "audio"] | None = None,
        range_header: str | None = Header(default=None, alias="Range"),
    ):
        try:
            session = clips.get(preview_id)
            stream = session.audio_preview if kind == "audio" else session.preview
            if stream is None:
                raise WebClipError("This source has no audio preview.")
            if stream.local:
                return FileResponse(
                    stream.local, media_type=stream.remote.content_type,
                    headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
                    background=BackgroundTask(session.touch),
                )
            body = await asyncio.to_thread(open_remote_media, stream.remote, range_header)
        except (WebClipExpired, ValueError, OSError) as error:
            raise _http_error(error) from error

        def chunks():
            try:
                yield from body.iter_bytes()
            except (RemoteMediaError, OSError):
                # The browser can seek or leave the preview during a transfer.
                return
            finally:
                body.close()
                session.touch()

        return StreamingResponse(
            chunks(), status_code=body.status, headers=_range_headers(body.headers, stream),
            background=BackgroundTask(body.close),
        )

    @router.post("/{preview_id}/import")
    async def import_web_clip(preview_id: str, body: ImportWebClip):
        try:
            return await asyncio.to_thread(
                clips.import_clip, preview_id, workspace=body.workspace, save_root=save_root(),
                start=body.start_time, end=body.end_time, mode=body.mode, resolution=body.resolution,
            )
        except (WebClipExpired, WebClipBusy, EditorProjectError, ValueError, OSError) as error:
            raise _http_error(error) from error

    @router.post("/{preview_id}/character")
    async def create_character_from_web_clip(preview_id: str, body: CreateCharacterFromClip):
        try:
            return await asyncio.to_thread(
                clips.create_character_from_clip, preview_id, clip_id=body.clip_id, name=body.name,
                use_video_voice=body.use_video_voice, save_root=save_root(),
            )
        except (WebClipExpired, WebClipBusy, EditorProjectError, ValueError, OSError) as error:
            raise _http_error(error) from error

    @router.delete("/{preview_id}", status_code=204, response_class=Response)
    def release_web_clip(preview_id: str):
        clips.release(preview_id)
        return Response(status_code=204)

    return router
