"""The quality gate Genblaze deliberately does not have an opinion about.

Genblaze guarantees you can PROVE what produced an asset. It does not judge whether the
asset is any good. For a publisher whose credibility depends on subject accuracy - an
aviation outlet cannot ship an image captioned "F-15" that is quietly an F-16 - provenance
without a verdict is only half the problem solved.

This grades a generated image against a VERIFIED public-domain reference using a local
vision model, and returns a structured verdict. The verdict is what drives the retry
lineage in pipeline.py, so a rejection becomes a recorded, explained link in the
provenance chain rather than a silently deleted file.
"""
from __future__ import annotations

import base64
import json
import os
import pathlib
import urllib.request

OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
VISION_MODEL = os.environ.get("HANGAR_CRITIC_MODEL", "llava:7b")
KEEP_MIN = int(os.environ.get("HANGAR_KEEP_MIN", "82"))
SOCKET_TIMEOUT = int(os.environ.get("HANGAR_CRITIC_SOCKET_TIMEOUT", "60"))
DEADLINE = int(os.environ.get("HANGAR_CRITIC_DEADLINE", "150"))
WARM_DEADLINE = int(os.environ.get("HANGAR_CRITIC_WARM_DEADLINE", "420"))

RUBRIC = """You are a strict technical reviewer for an aviation publisher.
Compare the generated image to the subject named below. Answer ONLY with compact JSON:
{"subject_correct": true|false, "is_artwork": true|false, "no_gibberish_text": true|false,
 "subject_fully_in_frame": true|false, "accuracy": 0-100, "reason": "<20 words"}
subject_correct must be false if the aircraft type is wrong or ambiguous.
is_artwork must be false if it looks like a photograph.
accuracy is how faithful the airframe geometry and markings are to the real subject.
Subject: %s
"""


def _b64(path):
    return base64.b64encode(pathlib.Path(path).read_bytes()).decode()


def grade(image_path, subject, keep_min=None):
    """Return a verdict dict. Never raises - an unreachable critic is UNDETERMINED,
    not a pass, because turning a failed probe into a verdict is how bad assets ship."""
    keep_min = KEEP_MIN if keep_min is None else keep_min
    body = json.dumps({
        "model": VISION_MODEL,
        "prompt": RUBRIC % subject,
        "images": [_b64(image_path)],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
        # Keep the vision model resident. A cold load was taking longer than the whole
        # deadline, so every run came back UNGRADED - the gate could not gate.
        "keep_alive": os.environ.get("HANGAR_CRITIC_KEEP_ALIVE", "30m"),
    }).encode()
    req = urllib.request.Request(OLLAMA + "/api/generate", data=body,
                                headers={"Content-Type": "application/json"})

    def _call():
        with urllib.request.urlopen(req, timeout=SOCKET_TIMEOUT) as fh:
            return json.load(fh).get("response") or "{}"

    # HARD DEADLINE. urlopen's timeout is per socket operation, so a server that holds
    # the connection open while it loads a model never trips it - which is exactly how a
    # job wedged for minutes and never released the single-run lock. Run the call on a
    # worker and abandon it on a wall-clock deadline instead.
    import concurrent.futures as _cf
    try:
        with _cf.ThreadPoolExecutor(max_workers=1) as ex:
            raw = ex.submit(_call).result(timeout=DEADLINE)
        v = json.loads(raw)
    except _cf.TimeoutError:
        return {"determined": False, "passed": False, "accuracy": 0, "gates": {},
                "reason": "critic exceeded the %ss deadline (model loading or overloaded)" % DEADLINE}
    except Exception as exc:
        return {"determined": False, "passed": False, "accuracy": 0, "gates": {},
                "reason": "critic unreachable: %s" % exc}

    gates = {k: bool(v.get(k)) for k in
             ("subject_correct", "is_artwork", "no_gibberish_text", "subject_fully_in_frame")}
    try:
        acc = int(v.get("accuracy") or 0)
    except Exception:
        acc = 0
    passed = all(gates.values()) and acc >= keep_min
    failed_gates = [k for k, ok in gates.items() if not ok]
    if not passed and not failed_gates:
        failed_gates = ["accuracy %d < %d" % (acc, keep_min)]
    return {"determined": True, "passed": passed, "accuracy": acc, "gates": gates,
            "failed_gates": failed_gates, "model": VISION_MODEL,
            "keep_min": keep_min, "reason": str(v.get("reason") or "")[:200]}


def warm(timeout=None):
    """Load the vision model before it is needed. Called at startup so the first real
    grade is not paying a cold-start cost it cannot afford."""
    body = json.dumps({"model": VISION_MODEL, "prompt": "ok", "stream": False,
                       "keep_alive": os.environ.get("HANGAR_CRITIC_KEEP_ALIVE", "30m")}).encode()
    req = urllib.request.Request(OLLAMA + "/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout or WARM_DEADLINE) as fh:
            fh.read()
        return True
    except Exception:
        return False
