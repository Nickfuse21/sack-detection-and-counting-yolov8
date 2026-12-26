"""HTTP API and web app.

POST /api/jobs           upload a clip (or give an rtsp:// camera) with a line
GET  /api/jobs/{id}      status, live counts, report when done
GET  /api/jobs/{id}/preview.jpg   latest annotated frame
GET  /api/jobs/{id}/files/{name}  report.json, events.csv, annotated.mp4
POST /api/jobs/{id}/stop finish a camera job now and write its report
POST /api/demo           run a generated conveyor clip with a known count
"""

from __future__ import annotations

import json
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

import cv2
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from sackcount import __version__
from sackcount.detectors import DetectorConfig, YoloTracker
from sackcount.geometry import CountLine
from sackcount.pipeline import CountingRun, RunConfig, hide_password
from sackcount.settings import settings
from sackcount.webhooks import WebhookSender

WEB = Path(__file__).resolve().parent.parent / "web"
FILES = {"report.json": "application/json", "events.csv": "text/csv", "annotated.mp4": "video/mp4"}


@dataclass
class Job:
    id: str
    name: str
    status: str = "queued"  # queued, running, done, failed, stopped
    created: float = field(default_factory=time.time)
    frame: int = 0
    total_frames: int | None = None
    counts: dict = field(default_factory=lambda: {"in": 0, "out": 0, "net": 0, "total": 0})
    recent: list = field(default_factory=list)
    expected: int | None = None
    truth: int | None = None
    report: dict | None = None
    error: str | None = None
    connected: bool = True  # False while a lost camera is being reconnected
    preview: bytes | None = None
    stop: threading.Event = field(default_factory=threading.Event)

    def public(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "created": self.created,
            "frame": self.frame,
            "total_frames": self.total_frames,
            "progress": round(self.frame / self.total_frames, 3) if self.total_frames else None,
            "counts": self.counts,
            "recent": self.recent[-8:],
            "expected": self.expected,
            "truth": self.truth,
            "report": self.report,
            "error": self.error,
            "connected": self.connected,
        }


class JobStore:
    def __init__(self, root: Path, make_tracker=YoloTracker) -> None:
        self.root = root
        self.make_tracker = make_tracker
        self.jobs: dict[str, Job] = {}
        self.pool = ThreadPoolExecutor(max_workers=1)  # one video at a time per CPU box
        self.webhook = WebhookSender(settings.webhook_url, settings.webhook_secret) if settings.webhook_url else None

    def dir(self, job_id: str) -> Path:
        return self.root / job_id

    def submit(self, job: Job, source: str, cfg: RunConfig, det: DetectorConfig) -> None:
        self.jobs[job.id] = job
        self.pool.submit(self._work, job, source, cfg, det)

    def _work(self, job: Job, source: str, cfg: RunConfig, det: DetectorConfig) -> None:
        job.status = "running"
        try:
            run = CountingRun(source, self.make_tracker(det), cfg, out_dir=self.dir(job.id))
            job.total_frames = run.total_frames
            for p in run:
                job.frame, job.counts = p.frame, p.counts
                if p.connected != job.connected:
                    job.connected = p.connected
                    if self.webhook:
                        state = "camera.back" if p.connected else "camera.lost"
                        self.webhook.send({"type": state, "job": job.id, "counts": p.counts})
                for e in p.new_events:
                    job.recent.append(e.to_dict())
                    if self.webhook:
                        self.webhook.send({"type": "count", "job": job.id, "counts": p.counts, "event": e.to_dict()})
                if p.preview is not None:
                    job.preview = cv2.imencode(".jpg", p.preview, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                if job.stop.is_set():
                    break
            job.report = run.report()
            if run.camera_lost:
                job.error = f"the camera did not come back within {cfg.reconnect_max_s:g} s"
            job.status = "stopped" if job.stop.is_set() or run.camera_lost else "done"
            if self.webhook:
                self.webhook.send({"type": "job.finished", "job": job.id, "report": {**job.report, "events": None}})
        except Exception as e:  # report the failure on the job instead of losing it in a thread
            job.status, job.error = "failed", str(e)


def parse_line(text: str) -> CountLine:
    try:
        x1, y1, x2, y2 = (float(v) for v in text.split(","))
    except ValueError as e:
        raise HTTPException(422, "line must be 'x1,y1,x2,y2' (fractions of the frame or pixels)") from e
    if (x1, y1) == (x2, y2):
        raise HTTPException(422, "line needs two different points")
    return CountLine((x1, y1), (x2, y2))


def create_app(store: JobStore | None = None) -> FastAPI:
    app = FastAPI(title="Sack counter", version=__version__)
    store = store or JobStore(settings.runs_dir)
    app.state.store = store

    def auth(x_api_key: Annotated[str | None, Header()] = None) -> None:
        if settings.api_key and x_api_key != settings.api_key:
            raise HTTPException(401, "missing or wrong X-API-Key")

    def get_job(job_id: str) -> Job:
        job = store.jobs.get(job_id)
        if not job:
            raise HTTPException(404, "no such job")
        return job

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True, "version": __version__, "weights": settings.weights}

    @app.post("/api/jobs", dependencies=[Depends(auth)], status_code=202)
    async def create_job(
        line: Annotated[str, Form()] = "0.5,0.05,0.5,0.95",
        file: Annotated[UploadFile | None, File()] = None,
        source: Annotated[str | None, Form()] = None,
        expected: Annotated[int | None, Form()] = None,
        prompts: Annotated[str | None, Form()] = None,
        conf: Annotated[float | None, Form()] = None,
        anchor: Annotated[str, Form()] = "center",
        stride: Annotated[int, Form()] = 1,
    ) -> dict:
        if (file is None) == (source is None):
            raise HTTPException(422, "send a video file or an rtsp:// source, not both")
        if source is not None and not source.startswith(("rtsp://", "rtsps://")):
            raise HTTPException(422, "source must be an rtsp:// camera URL")
        if anchor not in ("center", "bottom"):
            raise HTTPException(422, "anchor is 'center' or 'bottom'")
        job = Job(uuid.uuid4().hex[:12], name=file.filename if file else hide_password(source), expected=expected)
        if file is not None:
            target = store.dir(job.id) / "input" / Path(file.filename or "clip.mp4").name
            target.parent.mkdir(parents=True, exist_ok=True)
            limit = settings.max_upload_mb * 1024 * 1024
            size = 0
            with target.open("wb") as f:
                while chunk := await file.read(1 << 20):
                    size += len(chunk)
                    if size > limit:
                        f.close()
                        shutil.rmtree(store.dir(job.id), ignore_errors=True)
                        raise HTTPException(413, f"clip is over {settings.max_upload_mb} MB")
                    f.write(chunk)
            source = str(target)
        cfg = RunConfig(
            line=parse_line(line),
            expected=expected,
            anchor_mode=anchor,
            stride=max(1, stride),
            reconnect_max_s=settings.reconnect_max_s,
        )
        weights = "yoloe-11s-seg.pt" if prompts else settings.weights
        det = DetectorConfig(
            weights=weights,
            prompts=[p.strip() for p in prompts.split(",") if p.strip()] if prompts else [],
            conf=conf or settings.conf,
        )
        store.submit(job, source, cfg, det)
        return job.public()

    @app.post("/api/demo", dependencies=[Depends(auth)], status_code=202)
    def demo(sacks: int = 12, speed: float = 8.0, expected: int | None = None) -> dict:
        from sackcount.synth import Scene, write_video

        sacks = max(1, min(sacks, 40))
        job = Job(uuid.uuid4().hex[:12], name=f"Generated conveyor, {sacks} sacks", truth=sacks)
        job.expected = expected if expected is not None else sacks
        clip = store.dir(job.id) / "input" / "conveyor.mp4"
        clip.parent.mkdir(parents=True, exist_ok=True)
        write_video(clip, Scene(n_sacks=sacks, speed=max(3.0, min(speed, 14.0)), seed=int(time.time()) % 10_000))
        cfg = RunConfig(line=CountLine((0.55, 0.08), (0.55, 0.92)), expected=job.expected)
        store.submit(job, str(clip), cfg, DetectorConfig(weights=settings.weights, conf=settings.conf))
        return job.public()

    @app.get("/api/jobs")
    def list_jobs() -> list[dict]:
        jobs = sorted(store.jobs.values(), key=lambda j: j.created, reverse=True)
        return [{k: v for k, v in j.public().items() if k not in ("report", "recent")} for j in jobs]

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> dict:
        return get_job(job_id).public()

    @app.post("/api/jobs/{job_id}/stop", dependencies=[Depends(auth)])
    def stop(job_id: str) -> dict:
        job = get_job(job_id)
        job.stop.set()
        return job.public()

    @app.get("/api/jobs/{job_id}/preview.jpg")
    def preview(job_id: str) -> Response:
        job = get_job(job_id)
        if not job.preview:
            raise HTTPException(404, "no frame yet")
        return Response(job.preview, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/jobs/{job_id}/files/{name}")
    def files(job_id: str, name: str) -> FileResponse:
        job = get_job(job_id)
        if name not in FILES:
            raise HTTPException(404, "unknown file")
        path = store.dir(job.id) / name
        if not path.exists():
            raise HTTPException(404, "not written yet")
        return FileResponse(path, media_type=FILES[name], filename=f"{job.id}-{name}")

    @app.get("/api/jobs/{job_id}/report")
    def report(job_id: str) -> Response:
        job = get_job(job_id)
        if job.report is None:
            raise HTTPException(409, f"job is {job.status}")
        return Response(json.dumps(job.report), media_type="application/json")

    if WEB.exists():
        app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
    return app


app = create_app()
