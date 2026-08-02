"""HANGAR - provenance-gated generative media. FastAPI surface.

Deliberately small attack surface: no path parameters reach the filesystem, prompts are
composed server-side from a fixed template, subjects come from a fixed catalogue, and the
only links handed out are short-lived presigned GETs into a private bucket.
"""
from __future__ import annotations

import os
import pathlib

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from . import jobs, library
from .storage import build_sink

app = FastAPI(title="HANGAR", version="0.1.0", docs_url="/api/docs")


@app.on_event("startup")
async def _warm_critic():
    import threading

    from . import critic as _c
    threading.Thread(target=_c.warm, daemon=True).start()

UI = pathlib.Path(__file__).with_name("ui.html")


class GenerateRequest(BaseModel):
    subject: str = Field(max_length=80)
    style: str = Field(default="blueprint", max_length=32)
    max_attempts: int = Field(default=4, ge=1, le=5)


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(UI.read_text(encoding="utf-8"))


@app.get("/healthz")
async def healthz():
    return {"ok": True, "service": "hangar"}


@app.get("/api/catalogue")
async def catalogue():
    cat = jobs.subjects()
    _, sink_desc = build_sink()
    return {"subjects": sorted(cat), "reference_counts": {k: len(v) for k, v in cat.items()},
            "styles": sorted(jobs.STYLES), "capacity": jobs.capacity(),
            "storage": sink_desc, "bucket": library.bucket_stats()}


@app.post("/api/generate")
async def generate(req: GenerateRequest):
    job_id, err = jobs.start(req.subject, req.style, req.max_attempts)
    if err:
        raise HTTPException(status_code=429 if "limit" in err or "one generation" in err else 400,
                            detail=err)
    return {"job_id": job_id}


def _attempt_view(a):
    v = a.get("verdict") or {}
    return {
        "attempt": a.get("attempt"),
        "outcome": a.get("outcome"),
        "run_id": a.get("run_id"),
        "parent_run_id": a.get("parent_run_id"),
        "seed": a.get("seed"),
        "params": a.get("params"),
        "accuracy": v.get("accuracy"),
        "gates": v.get("gates"),
        "failed_gates": v.get("failed_gates"),
        "critic_model": v.get("model"),
        "critic_reason": v.get("reason"),
        "determined": v.get("determined"),
        "response_to_rejection": a.get("response_to_rejection"),
        "image": library.presign(a.get("asset_url")),
        "manifest": library.presign(a.get("manifest_uri")),
        "sha256": a.get("sha256"),
    }


@app.get("/api/job/{job_id}")
async def job(job_id: str):
    if not job_id.isalnum() or len(job_id) > 32:
        raise HTTPException(status_code=400, detail="bad job id")
    j = jobs.get(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="no such job")
    return {"id": j["id"], "subject": j["subject"], "style": j["style"], "state": j["state"],
            "error": j["error"], "started": j["started"], "max_attempts": j["max_attempts"],
            "attempts": [_attempt_view(a) for a in j["attempts"]],
            "rejected": sum(1 for a in j["attempts"] if a.get("outcome") == "REJECTED")}


@app.get("/api/jobs")
async def recent():
    return {"jobs": jobs.recent_jobs(), "capacity": jobs.capacity()}


@app.get("/api/manifest/{job_id}/{attempt}")
async def manifest(job_id: str, attempt: int):
    """Fetch the real provenance manifest from B2 - the proof, not a screenshot of it."""
    if not job_id.isalnum() or len(job_id) > 32:
        raise HTTPException(status_code=400, detail="bad job id")
    j = jobs.get(job_id)
    if not j or attempt < 1 or attempt > len(j["attempts"]):
        raise HTTPException(status_code=404, detail="no such attempt")
    m = library.fetch_manifest(j["attempts"][attempt - 1].get("manifest_uri"))
    if m is None:
        raise HTTPException(status_code=404, detail="manifest not retrievable")
    return JSONResponse(m)
