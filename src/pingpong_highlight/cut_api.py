"""Owner-only candidate editing and bounded, disposable preview renders."""

from __future__ import annotations

import tempfile
from pathlib import Path

import anyio
from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse

from pingpong_highlight import cuts
from pingpong_highlight.db import StateConflict
from pingpong_highlight.pipeline.media import MediaError, render_cut_preview
from pingpong_highlight.web import (
    MEDIA_CACHE_CONTROL,
    SELECTED_REEL_BUILD_SECONDS,
    SELECTED_REEL_TEMP_PREFIX,
    AuthenticatedUser,
    SelectedReelResponse,
    _watch_reel_disconnect,
)


def install(app, settings, job_and_upload, slots):
    database = app.state.database
    route = "/api/jobs/{job_id}/cuts"

    def context(job_id, user):
        job, upload = job_and_upload(job_id, user)
        if user.id != upload.user_id:
            raise HTTPException(404, "Job not found")
        if not cuts.available(job):
            raise HTTPException(409, "Analysis unavailable")
        return job, upload

    def source_path(upload):
        path = upload.path.resolve()
        if (
            not path.is_relative_to(settings.uploads_dir.resolve())
            or upload.path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != upload.size
        ):
            raise HTTPException(404, "Source unavailable")
        return path

    def read_sheet(job):
        try:
            return database.cut_review(job.id, cuts.generation(job)) or cuts.initial_sheet(job)
        except (TypeError, KeyError, ValueError, OverflowError) as exc:
            raise HTTPException(409, "Invalid candidate data") from exc

    def payload(sheet, **headers):
        return JSONResponse(sheet, headers={"Cache-Control": MEDIA_CACHE_CONTROL, **headers})

    @app.get(route)
    def get_cuts(job_id: str, user: AuthenticatedUser):
        job, _ = context(job_id, user)
        return payload(read_sheet(job))

    @app.get(route + "/export")
    def export(job_id: str, user: AuthenticatedUser):
        job, _ = context(job_id, user)
        sheet = read_sheet(job)
        return payload(
            sheet | {"exported_revision": (job.result or {}).get("cut_revision")},
            **{"Content-Disposition": f'attachment; filename="cuts-{job.id}.json"'},
        )

    @app.post(route)
    def save(job_id: str, edit: cuts.Edit, user: AuthenticatedUser):
        job, _ = context(job_id, user)
        sheet = read_sheet(job)
        try:
            change = cuts.apply_edit(sheet, edit)
            database.save_cut_review(job, sheet, change=change)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except StateConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        return payload(sheet)

    @app.post(route + "/render", status_code=202)
    def render(job_id: str, version: cuts.Revision, user: AuthenticatedUser):
        job, upload = context(job_id, user)
        source_path(upload)
        sheet = read_sheet(job)
        try:
            cuts.check_version(sheet, version)
            if not cuts.picks(sheet):
                raise HTTPException(422, "Select at least one clip")
            if (job.result or {}).get("cut_revision") == version.revision:
                raise HTTPException(409, "Already rendered")
            database.save_cut_review(job, sheet, render=True)
        except StateConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        app.state.jobs.enqueue(job.id)
        return {"revision": version.revision, "job_id": job.id}

    @app.get(route + "/preview")
    async def preview(
        job_id: str,
        generation: str,
        start_ms: int,
        end_ms: int,
        request: Request,
        user: AuthenticatedUser,
    ) -> Response:
        job, upload = context(job_id, user)
        if cuts.generation(job) != generation:
            raise HTTPException(409, "Analysis changed")
        length = round(job.result["media"]["duration"] * 1000)
        if not 0 <= start_ms < end_ms <= length or end_ms - start_ms > cuts.MAX_MS + 20000:
            raise HTTPException(422, "Invalid preview range")
        path = source_path(upload)
        try:
            slots.acquire_nowait()
        except anyio.WouldBlock as exc:
            raise HTTPException(503, "Preview busy", headers={"Retry-After": "2"}) from exc
        directory = None
        response = None

        def release():
            try:
                if directory:
                    directory.cleanup()
            finally:
                slots.release()

        try:
            directory = tempfile.TemporaryDirectory(
                dir=settings.work_dir, prefix=SELECTED_REEL_TEMP_PREFIX
            )
            target = Path(directory.name) / "preview.mp4"
            failure = None
            with anyio.CancelScope() as disconnected:
                async with anyio.create_task_group() as group:
                    group.start_soon(_watch_reel_disconnect, request, disconnected)
                    try:
                        with anyio.fail_after(SELECTED_REEL_BUILD_SECONDS):
                            await render_cut_preview(path, target, start_ms, end_ms)
                    except (TimeoutError, MediaError, OSError) as exc:
                        failure = exc
                    finally:
                        group.cancel_scope.cancel()
            if disconnected.cancel_called:
                return Response(status_code=499)
            if failure:
                raise failure
            current, _ = context(job_id, user)
            if cuts.generation(current) != generation:
                raise HTTPException(409, "Analysis changed")
            response = SelectedReelResponse(target, release)
            response.headers["Content-Disposition"] = 'inline; filename="preview.mp4"'
            return response
        except TimeoutError as exc:
            raise HTTPException(504, "Preview timed out") from exc
        except (MediaError, OSError) as exc:
            raise HTTPException(422, "Preview failed") from exc
        finally:
            if response is None:
                release()
