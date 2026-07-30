"""LocalDiffusionProvider - a Genblaze provider backed by the operator's own GPU.

Genblaze ships adapters for hosted providers (OpenAI, Google, Runway, GMI Cloud, ...). This
adds the one it does not have: local inference. That matters for this app specifically. The
whole design turns on a strict quality gate that THROWS MOST ATTEMPTS AWAY - and paying a
hosted provider per discarded attempt is exactly what pressures teams into shipping the first
plausible output instead of gating at all. Attempts on hardware you already own cost nothing,
so the gate can afford to be strict.

It does not reimplement generation: it shells out to the operator's existing, proven
SDXL + canny-ControlNet generator (the same entry point their nightly art engine has used for
months), so there is exactly one generator on the box and this is a Genblaze-shaped door onto it.

Implements SyncProvider.generate(step) -> Step; Genblaze wraps that into the
submit/poll/fetch_output lifecycle, so runs still produce a canonical provenance manifest.
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import subprocess
import tempfile
import time

from genblaze_core.exceptions import ProviderError
from genblaze_core.models.asset import Asset
from genblaze_core.models.enums import ProviderErrorCode
from genblaze_core.providers.base import SyncProvider

# genblaze_core._utils.ALLOWED_FILE_ROOTS restricts file:// sources to the temp root, so
# generation STAGES in temp and B2 holds the durable copy. Local disk is scratch; the
# bucket is the record.
OUT_DIR = pathlib.Path(os.environ.get(
    "HANGAR_OUT", str(pathlib.Path(tempfile.gettempdir()) / "hangar_out")))

MAXIMUS_HOME = pathlib.Path(os.environ.get("MAXIMUS_HOME", str(pathlib.Path.home() / "maximus")))
GEN_CN = pathlib.Path(os.environ.get("HANGAR_GEN_CN", str(MAXIMUS_HOME / "cohort" / "image_gen_cn.py")))
GEN_PY = pathlib.Path(os.environ.get("HANGAR_GEN_PY", str(pathlib.Path.home() / "flux_venv" / "bin" / "python")))


class LocalDiffusionProvider(SyncProvider):
    """SDXL + canny ControlNet on local hardware, exposed as a Genblaze provider."""

    name = "local-diffusion"

    def __init__(self, *, timeout: int = 1200, **kw):
        super().__init__(**kw)
        self._timeout = timeout

    def generate(self, step, config=None):
        params = dict(step.params or {})
        ref = params.get("reference_image")
        if not ref or not pathlib.Path(str(ref)).exists():
            # Deliberate: HANGAR grades every output against a VERIFIED reference. Without
            # one there is nothing to be accurate TO, so refuse rather than generate
            # something unverifiable.
            raise ProviderError(
                "HANGAR requires a verified reference image - accuracy is measured against it",
                error_code=ProviderErrorCode.INVALID_INPUT)

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = OUT_DIR / ("%s-%d.png" % ((step.model or "sdxl").replace("/", "-"),
                                        int(time.time() * 1000)))

        cmd = [str(GEN_PY), str(GEN_CN),
               "--mode", str(params.get("mode", "txt2img")),
               "--prompt", step.prompt or "",
               "--out", str(out),
               "--ref", str(ref),
               "--cn_scale", str(params.get("control_strength", 0.65)),
               "--steps", str(params.get("steps", 32)),
               "--lo", str(params.get("canny_lo", 60)),
               "--hi", str(params.get("canny_hi", 160)),
               # framing headroom - the critic escalates this when it reports a cropped subject.
               # If this were not threaded through, the retry would change nothing and the
               # lineage would record a response that never actually happened.
               "--margin", str(params.get("framing_margin", 0.12))]
        if step.seed is not None:
            cmd += ["--seed", str(step.seed)]

        started = time.time()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self._timeout)
        except subprocess.TimeoutExpired as exc:
            raise ProviderError("local inference timed out after %ss" % self._timeout,
                                error_code=ProviderErrorCode.TIMEOUT) from exc
        if proc.returncode != 0 or not out.exists():
            raise ProviderError(
                "local inference failed: %s" % (proc.stderr or proc.stdout or "")[-400:],
                error_code=ProviderErrorCode.MODEL_ERROR)

        raw = out.read_bytes()
        step.assets.append(Asset(
            url=out.as_uri(),
            media_type="image/png",
            sha256=hashlib.sha256(raw).hexdigest(),
            size_bytes=len(raw),
            metadata={
                "local_path": str(out),
                "generator": str(GEN_CN),
                "reference_image": str(ref),
                "control_strength": params.get("control_strength"),
                "steps": params.get("steps"),
                "framing_margin": params.get("framing_margin", 0.12),
                "wall_seconds": round(time.time() - started, 1),
                "hardware": os.environ.get("HANGAR_GPU_LABEL", "local GPU"),
            },
        ))
        step.cost_usd = 0          # the point: a discarded attempt costs nothing
        return step
