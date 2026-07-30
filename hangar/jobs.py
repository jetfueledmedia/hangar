"""Job runner + the abuse limits that make this safe to expose publicly.

This app gets a public URL so hackathon judges can use it, which means anonymous
strangers can spend time on a GPU that belongs to someone. The limits below are the
reason that is acceptable: ONE generation at a time, a hard hourly cap, a fixed
catalogue of subjects, and a prompt that is composed server-side from a template
rather than accepted raw from the caller.
"""
from __future__ import annotations

import os
import pathlib
import threading
import time
import uuid

MAX_PER_HOUR = int(os.environ.get("HANGAR_MAX_PER_HOUR", "12"))
REF_DIR = pathlib.Path(os.environ.get(
    "HANGAR_REF_DIR", str(pathlib.Path.home() / "maximus" / "cohort" / "aircraft_refs")))

STYLES = {
    "blueprint": ("technical cutaway blueprint illustration of a {subject}, clean line art, "
                  "annotated panel lines, drafting paper, no text labels"),
    "painting": ("dramatic painterly illustration of a {subject} in flight, oil-on-canvas "
                 "texture, cinematic light, no text"),
}

_lock = threading.Lock()
_jobs = {}
_recent = []
_running = None


def subjects():
    """The fixed catalogue: every aircraft we hold a VERIFIED reference for."""
    out = {}
    if REF_DIR.is_dir():
        for f in sorted(REF_DIR.iterdir()):
            if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            name = f.stem.rsplit("_", 1)[0].replace("_", " ")
            out.setdefault(name, []).append(str(f))
    return out


def _prune():
    cutoff = time.time() - 3600
    while _recent and _recent[0] < cutoff:
        _recent.pop(0)


def capacity():
    with _lock:
        _prune()
        return {"used_last_hour": len(_recent), "limit": MAX_PER_HOUR,
                "busy": _running is not None,
                "remaining": max(0, MAX_PER_HOUR - len(_recent))}


def get(job_id):
    return _jobs.get(job_id)


def recent_jobs(n=12):
    js = sorted(_jobs.values(), key=lambda j: j["started"], reverse=True)
    return [{k: v for k, v in j.items() if k != "report"} for j in js[:n]]


def start(subject, style, max_attempts=4):
    """Admit a job, or explain exactly why not."""
    global _running
    cat = subjects()
    if subject not in cat:
        return None, "unknown subject - pick one from the catalogue"
    if style not in STYLES:
        return None, "unknown style"
    max_attempts = max(1, min(int(max_attempts), 5))
    with _lock:
        _prune()
        if _running is not None:
            return None, "one generation at a time - a run is already using the GPU"
        if len(_recent) >= MAX_PER_HOUR:
            return None, "hourly limit reached (%d) - try again shortly" % MAX_PER_HOUR
        job_id = uuid.uuid4().hex[:12]
        _recent.append(time.time())
        _running = job_id
    job = {"id": job_id, "subject": subject, "style": style, "state": "running",
           "attempts": [], "started": time.time(), "error": None, "report": None,
           "max_attempts": max_attempts}
    _jobs[job_id] = job
    threading.Thread(target=_run, args=(job, cat[subject][0]), daemon=True).start()
    return job_id, None


def _run(job, reference):
    global _running
    from .pipeline import run_gated
    try:
        rep = run_gated(
            subject=job["subject"],
            prompt=STYLES[job["style"]].format(subject=job["subject"]),
            reference_image=reference,
            model="sdxl",
            max_attempts=job["max_attempts"],
            progress=lambda rec: job["attempts"].append(rec),
        )
        job["report"] = rep
        job["state"] = "kept" if rep.get("kept") else "exhausted"
    except Exception as exc:
        job["state"] = "error"
        job["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
    finally:
        job["finished"] = time.time()
        with _lock:
            _running = None
