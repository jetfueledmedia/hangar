"""The gated pipeline: generate -> grade -> retry as a LINKED child run.

The idea the entry rests on:

Genblaze already links every run to its predecessor through ``parent_run_id``. If the
thing that decides whether to retry is a quality gate, then that chain stops being a
version history and becomes an AUDIT TRAIL OF REJECTIONS - each link records what was
attempted, what the reviewer objected to, and what changed in response. The asset you
finally publish arrives carrying the evidence of everything that was thrown away to get
there, which is precisely what a publisher needs when asked "how do you know this is
right?".

Rejected attempts are never deleted. They are written to B2 alongside the kept asset.
"""
from __future__ import annotations

import json
import os
import pathlib
import random
import time

from genblaze_core import Modality, Pipeline

from . import critic as critic_mod
from .local_provider import LocalDiffusionProvider
from .storage import build_sink

LEDGER = pathlib.Path(os.environ.get("HANGAR_LEDGER", str(pathlib.Path.home() / "hangar" / "_ledger")))
MAX_ATTEMPTS = int(os.environ.get("HANGAR_MAX_ATTEMPTS", "4"))


def _escalate(params, verdict, attempt):
    """Turn the reviewer's objection into a concrete parameter change.

    A retry that changes nothing is noise. Each objection maps to a specific lever, so
    the lineage shows cause and response rather than a reroll.
    """
    p = dict(params)
    gates = verdict.get("gates") or {}
    notes = []
    if not gates.get("subject_correct"):
        p["control_strength"] = round(min(0.95, p.get("control_strength", 0.65) + 0.15), 2)
        notes.append("wrong/ambiguous subject -> tighten reference conditioning to %.2f" % p["control_strength"])
    if not gates.get("is_artwork"):
        p["guidance"] = round(min(12.0, p.get("guidance", 6.0) + 1.5), 1)
        notes.append("drifted photographic -> raise style guidance to %.1f" % p["guidance"])
    if not gates.get("subject_fully_in_frame"):
        p["framing_margin"] = round(p.get("framing_margin", 0.08) + 0.06, 2)
        notes.append("cropped -> widen framing margin to %.2f" % p["framing_margin"])
    if not gates.get("no_gibberish_text"):
        notes.append("gibberish lettering -> suppress text in prompt")
    if not notes:
        p["steps"] = min(60, p.get("steps", 30) + 8)
        notes.append("below accuracy threshold -> raise sampler steps to %d" % p["steps"])
    return p, "; ".join(notes)


def run_gated(subject, prompt, reference_image=None, model="sdxl",
              max_attempts=None, params=None, progress=None):
    """Generate until the gate passes. Returns the full attempt history."""
    max_attempts = max_attempts or MAX_ATTEMPTS
    sink, sink_desc = build_sink()
    provider = LocalDiffusionProvider()
    params = dict(params or {})
    params.setdefault("guidance", 6.0)
    params.setdefault("steps", 30)
    params.setdefault("framing_margin", 0.12)
    if reference_image:
        params["reference_image"] = str(reference_image)
        params.setdefault("control_strength", 0.65)

    attempts, prev, kept = [], None, None
    for n in range(1, max_attempts + 1):
        seed = random.randint(1, 2 ** 31 - 1)
        pl = Pipeline("hangar-%s" % subject.lower().replace(" ", "-"))
        if prev is not None:
            pl = pl.from_result(prev)          # <- the lineage link
        result = pl.step(provider, model=model, prompt=prompt,
                         modality=Modality.IMAGE, seed=seed, **params).run(
                             sink=sink, timeout=1200, raise_on_failure=True)

        step = result.run.steps[-1]
        asset = step.assets[0]
        local = (asset.metadata or {}).get("local_path")
        verdict = critic_mod.grade(local, subject) if local else {
            "determined": False, "passed": False, "reason": "no local asset to grade"}

        rec = {"attempt": n, "run_id": result.run.run_id,
               "parent_run_id": result.run.parent_run_id,
               "seed": seed, "params": {k: v for k, v in params.items()},
               "asset_url": asset.url, "sha256": asset.sha256,
               "manifest_uri": getattr(result.manifest, "manifest_uri", None),
               "verdict": verdict, "ts": time.time()}

        if not verdict.get("determined"):
            # UNDETERMINED is not a rejection. Escalating here would burn the remaining
            # attempts against a critic that cannot answer, and the lineage would record
            # parameter changes made in response to nothing. Stop and say so.
            rec["outcome"] = "UNGRADED"
            attempts.append(rec)
            if progress:
                progress(rec)
            break

        if verdict.get("passed"):
            rec["outcome"] = "KEPT"
            attempts.append(rec)
            kept = rec
            if progress:
                progress(rec)
            break

        params, why = _escalate(params, verdict, n)
        rec["outcome"] = "REJECTED"
        rec["response_to_rejection"] = why
        attempts.append(rec)
        if progress:
            progress(rec)
        prev = result

    LEDGER.mkdir(parents=True, exist_ok=True)
    report = {"subject": subject, "prompt": prompt, "sink": sink_desc,
              "attempts": attempts, "kept": kept,
              "rejected_count": sum(1 for a in attempts if a["outcome"] == "REJECTED"),
              "ts": time.time()}
    (LEDGER / ("%s-%d.json" % (subject.lower().replace(" ", "-"), int(time.time())))).write_text(
        json.dumps(report, indent=1))
    return report
