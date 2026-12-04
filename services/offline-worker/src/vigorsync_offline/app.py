"""Internal adapter around the vendored VLS RepChain runtime."""

from __future__ import annotations

import os
import re
import secrets
import shutil
import sys
import json
import logging
import threading
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field


_PACKAGE_ROOT = Path(__file__).resolve().parent


def _environment_path(name: str, default: Path) -> Path:
    value = os.getenv(name, "").strip()
    return (
        Path(value).expanduser().resolve()
        if value
        else default.expanduser().resolve()
    )


if getattr(sys, "frozen", False):
    RESOURCE_DEFAULT = Path(
        getattr(sys, "_MEIPASS", _PACKAGE_ROOT)
    ).resolve()
    SERVICE_ROOT = RESOURCE_DEFAULT / "services" / "offline-worker"
    PROJECT_DEFAULT = (
        Path(os.getenv("LOCALAPPDATA") or Path.home()).resolve()
        / "VigorSync"
    )
else:
    SERVICE_ROOT = _PACKAGE_ROOT.parents[1]
    PROJECT_DEFAULT = SERVICE_ROOT.parents[1]
    RESOURCE_DEFAULT = PROJECT_DEFAULT

PROJECT_ROOT = _environment_path(
    "VIGORYSYNC_PROJECT_ROOT",
    PROJECT_DEFAULT,
)
RESOURCE_ROOT = _environment_path(
    "VIGORYSYNC_RESOURCE_ROOT",
    RESOURCE_DEFAULT,
)
VLS_ROOT = _environment_path(
    "VIGORYSYNC_VLS_ROOT",
    SERVICE_ROOT / "vendor" / "vls",
)
VLS_BACKEND = VLS_ROOT / "web" / "backend"
VLS_REPCHAIN = VLS_BACKEND / "app" / "repchain"

os.environ.setdefault(
    "VLS_WEBDATA_ROOT",
    str(PROJECT_ROOT / "webdata" / "offline"),
)
os.environ.setdefault("VLS_PYTHON_EXE", sys.executable)
if str(VLS_BACKEND) not in sys.path:
    sys.path.insert(0, str(VLS_BACKEND))
if str(VLS_REPCHAIN) not in sys.path:
    sys.path.insert(0, str(VLS_REPCHAIN))

# The vendored VLS app resolves configs/models relative to its package root.
from app.core import config as vls_config  # noqa: E402
from app.main import app  # noqa: E402
from app.schemas.jobs import JobRecord  # noqa: E402
from app.storage import db as vls_db  # noqa: E402
from app.workers.manager import manager as vls_manager  # noqa: E402

from .realtime_bridge import enrich_job_realtime_review  # noqa: E402
from .plank_analysis import analyze_plank  # noqa: E402


logger = logging.getLogger("uvicorn.error")
_JOB_IO_LOCK = threading.Lock()
_SESSION_ID = re.compile(r"^s_[A-Za-z0-9_-]{6,64}$")
_JOB_ID = re.compile(r"^job_[A-Za-z0-9_-]{6,64}$")
_PLANK_JOB_ID = re.compile(r"^job_plank_[A-Za-z0-9_-]{6,64}$")
_ARTIFACT_ROUTE = re.compile(
    r"^/api/v1/jobs/(job_[A-Za-z0-9_-]{6,64})/"
    r"(?:result|feedback-report)$"
)
_OFFLINE_TOKEN = os.getenv(
    "VIGORYSYNC_OFFLINE_INTERNAL_TOKEN",
    "vigorsync-offline-dev",
)
_SESSION_ROOT = Path(
    os.getenv(
        "VIGORYSYNC_SESSION_ROOT",
        str(PROJECT_ROOT / "webdata" / "sessions"),
    )
).resolve()


class EnqueueJobRequest(BaseModel):
    job_id: str
    session_id: str
    source_path: str
    exercise: Literal["squat", "pushup"]
    view: str
    rotation: str = "none"
    trim_start_frame: int = Field(default=0, ge=0)
    trim_end_frame: int = Field(default=0, ge=0)
    realtime_events_path: str | None = None


class PlankJobRequest(BaseModel):
    job_id: str
    session_id: str
    landmarks_path: str
    summary_path: str | None = None
    target_seconds: int | None = Field(default=None, ge=0)
    view: str = "side_left"


def _require_internal(
    token: Annotated[
        str | None,
        Header(alias="X-Internal-Token"),
    ] = None,
) -> None:
    if not token or not secrets.compare_digest(token, _OFFLINE_TOKEN):
        raise HTTPException(status_code=401, detail="invalid_internal_token")


def _safe_source(value: str) -> Path:
    source = Path(value).expanduser().resolve()
    # Resolve the root too: Windows may hand out 8.3 short paths (XIAOYA~1)
    # while the source path resolves to the long form.
    session_root = Path(_SESSION_ROOT).resolve()
    try:
        source.relative_to(session_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="source_outside_session_root") from exc
    if not source.is_file():
        raise HTTPException(status_code=400, detail="source_missing")
    if source.suffix.lower() not in vls_config.ALLOWED_VIDEO_SUFFIXES:
        raise HTTPException(status_code=400, detail="unsupported_video_type")
    return source


def _safe_realtime_events(
    value: str | None,
    session_id: str,
) -> Path | None:
    if not value:
        return None
    source = Path(value).expanduser().resolve()
    session_root = (_SESSION_ROOT / session_id).resolve()
    try:
        source.relative_to(session_root)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="realtime_events_outside_session",
        ) from exc
    if not source.is_file():
        raise HTTPException(status_code=400, detail="realtime_events_missing")
    if source.suffix.lower() != ".jsonl":
        raise HTTPException(
            status_code=400,
            detail="invalid_realtime_events_type",
        )
    return source


@app.post(
    "/internal/v1/jobs",
    status_code=202,
    response_model=JobRecord,
    dependencies=[Depends(_require_internal)],
)
def enqueue_job(payload: EnqueueJobRequest) -> JobRecord:
    if not _JOB_ID.fullmatch(payload.job_id):
        raise HTTPException(status_code=400, detail="invalid_job_id")
    if not _SESSION_ID.fullmatch(payload.session_id):
        raise HTTPException(status_code=400, detail="invalid_session_id")
    existing = vls_db.get_job(payload.job_id)
    if existing is not None:
        return existing

    source = _safe_source(payload.source_path)
    realtime_events = _safe_realtime_events(
        payload.realtime_events_path,
        payload.session_id,
    )
    job_dir = vls_config.JOBS_DIR / payload.job_id
    input_dir = job_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    target = input_dir / f"source{source.suffix.lower()}"
    if target.exists():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
    if realtime_events is not None:
        shutil.copy2(
            realtime_events,
            input_dir / "realtime-events.jsonl",
        )

    request = {
        "source_kind": "upload",
        "sample_id": None,
        "suffix": source.suffix.lower(),
        "exercise": payload.exercise,
        "view": payload.view,
        "rotation": payload.rotation,
        "filename": source.name,
        "bytes": target.stat().st_size,
        "session_id": payload.session_id,
        "trim": {
            "start_frame": payload.trim_start_frame,
            "end_frame": payload.trim_end_frame,
        },
        "realtime_events_path": (
            "input/realtime-events.jsonl"
            if realtime_events is not None
            else None
        ),
    }
    record = JobRecord(
        job_id=payload.job_id,
        source_kind="upload",
        sample_id=None,
        filename=source.name,
        exercise=payload.exercise,
        view=payload.view,
        upload_bytes=request["bytes"],
        status="queued",
        stage="queued",
        progress=0.0,
        created_at=vls_db.utcnow(),
        pipeline_version="vigorsync-repchain-v3",
    )
    (job_dir / "job.json").write_text(
        __import__("json").dumps(request, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    vls_db.insert_job(record, request)
    vls_manager.enqueue(payload.job_id)
    return record


def _safe_session_file(
    value: str,
    session_id: str,
    suffixes: set[str],
) -> Path:
    source = Path(value).expanduser().resolve()
    session_root = (_SESSION_ROOT / session_id).resolve()
    try:
        source.relative_to(session_root)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="file_outside_session",
        ) from exc
    if not source.is_file():
        raise HTTPException(status_code=400, detail="file_missing")
    if source.suffix.lower() not in suffixes:
        raise HTTPException(status_code=400, detail="unsupported_file_type")
    return source


def _plank_job_dir(job_id: str) -> Path:
    return vls_config.JOBS_DIR / job_id


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with _JOB_IO_LOCK:
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(path)


def _read_json_file(path: Path) -> dict[str, Any]:
    with _JOB_IO_LOCK:
        return json.loads(path.read_text(encoding="utf-8"))


def _run_plank_job(
    job_dir: Path,
    landmarks_path: Path,
    summary_path: Path | None,
    request: PlankJobRequest,
) -> None:
    job_file = job_dir / "job.json"
    try:
        _write_json_atomic(
            job_file,
            {
                "job_id": request.job_id,
                "status": "running",
                "stage": "analyzing",
                "progress": 0.1,
                "error_code": None,
                "error_message": None,
            },
        )
        result = analyze_plank(
            landmarks_path,
            summary_path,
            view=request.view,
            target_seconds=request.target_seconds,
            project_root=RESOURCE_ROOT,
        )
        _write_json_atomic(job_dir / "result.json", result)
        _write_json_atomic(
            job_file,
            {
                "job_id": request.job_id,
                "status": "succeeded",
                "stage": "completed",
                "progress": 1.0,
                "error_code": None,
                "error_message": None,
            },
        )
    except Exception as exc:  # noqa: BLE001 - surface failure to core
        logger.exception("plank analysis failed job_id=%s", request.job_id)
        _write_json_atomic(
            job_file,
            {
                "job_id": request.job_id,
                "status": "failed",
                "stage": "failed",
                "progress": 0.0,
                "error_code": "plank_analysis_failed",
                "error_message": str(exc)[:512],
            },
        )


@app.post(
    "/internal/v1/plank-jobs",
    status_code=202,
    dependencies=[Depends(_require_internal)],
)
def enqueue_plank_job(payload: PlankJobRequest) -> dict[str, Any]:
    if not _PLANK_JOB_ID.fullmatch(payload.job_id):
        raise HTTPException(status_code=400, detail="invalid_plank_job_id")
    if not _SESSION_ID.fullmatch(payload.session_id):
        raise HTTPException(status_code=400, detail="invalid_session_id")
    job_dir = _plank_job_dir(payload.job_id)
    job_file = job_dir / "job.json"
    if job_file.is_file():
        return _read_json_file(job_file)

    landmarks = _safe_session_file(
        payload.landmarks_path,
        payload.session_id,
        {".jsonl"},
    )
    summary = (
        _safe_session_file(payload.summary_path, payload.session_id, {".json"})
        if payload.summary_path
        else None
    )
    job_dir.mkdir(parents=True, exist_ok=True)
    status = {
        "job_id": payload.job_id,
        "status": "queued",
        "stage": "queued",
        "progress": 0.0,
        "error_code": None,
        "error_message": None,
    }
    _write_json_atomic(job_file, status)
    threading.Thread(
        target=_run_plank_job,
        args=(job_dir, landmarks, summary, payload),
        daemon=True,
        name=f"plank-{payload.job_id}",
    ).start()
    return status


@app.get(
    "/internal/v1/plank-jobs/{job_id}",
    dependencies=[Depends(_require_internal)],
)
def get_plank_job(job_id: str) -> dict[str, Any]:
    if not _PLANK_JOB_ID.fullmatch(job_id):
        raise HTTPException(status_code=400, detail="invalid_plank_job_id")
    job_file = _plank_job_dir(job_id) / "job.json"
    if not job_file.is_file():
        raise HTTPException(status_code=404, detail="plank_job_not_found")
    return _read_json_file(job_file)


@app.get(
    "/internal/v1/plank-jobs/{job_id}/result",
    dependencies=[Depends(_require_internal)],
)
def get_plank_result(job_id: str) -> dict[str, Any]:
    if not _PLANK_JOB_ID.fullmatch(job_id):
        raise HTTPException(status_code=400, detail="invalid_plank_job_id")
    job_dir = _plank_job_dir(job_id)
    job_file = job_dir / "job.json"
    if not job_file.is_file():
        raise HTTPException(status_code=404, detail="plank_job_not_found")
    if _read_json_file(job_file).get("status") != "succeeded":
        raise HTTPException(status_code=409, detail="plank_result_not_ready")
    result_file = job_dir / "result.json"
    if not result_file.is_file():
        raise HTTPException(status_code=404, detail="plank_result_not_found")
    return _read_json_file(result_file)


@app.middleware("http")
async def attach_realtime_review(request: Request, call_next):
    match = _ARTIFACT_ROUTE.fullmatch(request.url.path)
    if match:
        try:
            enrich_job_realtime_review(
                vls_config.JOBS_DIR / match.group(1),
                RESOURCE_ROOT,
            )
        except Exception:
            logger.exception(
                "realtime review enrichment failed job_id=%s",
                match.group(1),
            )
    return await call_next(request)


def _prioritize_internal_routes() -> None:
    """Register internal plank routes ahead of the vendored SPA fallback."""
    prefix = "/internal/v1/plank-jobs"
    routes = app.router.routes
    plank_routes = [
        route
        for route in routes
        if str(getattr(route, "path", "")).startswith(prefix)
    ]
    if plank_routes:
        remaining = [route for route in routes if route not in plank_routes]
        routes[:] = plank_routes + remaining


_prioritize_internal_routes()


def run() -> None:
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=int(os.getenv("VIGORYSYNC_OFFLINE_PORT", "8030")),
        log_level="info",
    )
