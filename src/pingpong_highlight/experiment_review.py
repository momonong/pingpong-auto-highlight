"""Authenticated playback of an owner's published experiment review."""

import json
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from pingpong_highlight.config import Settings
from pingpong_highlight.deployment import html_page
from pingpong_highlight.web import AuthenticatedUser, MediaFileResponse


def install(app: FastAPI, settings: Settings, static_dir: Path) -> None:
    directory = settings.data_dir / "experiment-review"
    base = settings.root_path + "/api/experiment-review"

    def owned_catalog(request, user, name="current"):
        if not getattr(request.state, "auth_session_id", None):
            raise HTTPException(401, "Sign in to view the experiment")
        try:
            index = json.loads((directory / f"{name}.json").read_bytes())
        except FileNotFoundError as exc:
            raise HTTPException(404, "No published experiment") from exc
        if index["owner_id"] != user.id:
            raise HTTPException(403, "This experiment belongs to another account")
        return index

    def media_entry(entry, media_base=base + "/media/"):
        return {
            **{key: value for key, value in entry.items() if key != "media"},
            "media_url": media_base + entry["media"],
        }

    def serve_media(media_id, request, allowed_media):
        if not re.fullmatch(r"[0-9a-f]{64}", media_id) or not any(
            entry["media"] == media_id for entry in allowed_media
        ):
            raise HTTPException(404, "Unknown review media")
        path = directory / "media" / (media_id + ".mp4")
        if path.is_symlink() or not path.is_file():
            raise HTTPException(404, "Review media unavailable")
        return MediaFileResponse(path, request, media_type="video/mp4")

    @app.get("/experiment")
    def experiment_page():
        return html_page(static_dir / "experiment" / "index.html", settings.root_path)

    @app.get("/api/experiment-review")
    def experiment_catalog(request: Request, user: AuthenticatedUser):
        index = owned_catalog(request, user)
        return {
            "title": index["title"],
            "model": index["model"],
            "summary": index["summary"],
            "reel": media_entry(index["reel"]),
            "clips": [media_entry(clip) for clip in index["clips"]],
        }

    @app.get("/api/experiment-review/media/{media_id}")
    def experiment_video(media_id: str, request: Request, user: AuthenticatedUser):
        index = owned_catalog(request, user)
        return serve_media(media_id, request, (index["reel"], *index["clips"]))

    @app.get("/experiment/recut")
    def recut_page():
        return html_page(static_dir / "experiment" / "recut.html", settings.root_path)

    @app.get("/api/experiment-review/recut")
    def recut_catalog(request: Request, user: AuthenticatedUser):
        index = owned_catalog(request, user, "recut")
        media_base = base + "/recut/media/"
        return {
            "reel": media_entry(index["reel"], media_base),
            "samples": [
                {
                    "id": item["id"],
                    "reel_start_sec": item["reel_start_sec"],
                    "original": media_entry(item["original"], media_base),
                    "recut": media_entry(item["recut"], media_base),
                }
                for item in index["samples"]
            ],
        }

    @app.get("/api/experiment-review/recut/media/{media_id}")
    def recut_video(media_id: str, request: Request, user: AuthenticatedUser):
        index = owned_catalog(request, user, "recut")
        comparison_media = (
            item[version] for item in index["samples"] for version in ("original", "recut")
        )
        return serve_media(media_id, request, (index["reel"], *comparison_media))
