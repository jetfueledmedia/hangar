# HANGAR — provenance-gated generative media

**Backblaze Generative Media Hackathon entry.** Built on [Genblaze](https://github.com/backblaze-labs/genblaze) + Backblaze B2.

---

## The problem

Genblaze can prove *what produced* an asset. It has no opinion about whether the asset is
**right**.

For a publisher whose credibility rests on subject accuracy, that is only half the problem.
Jet Fueled Media is an aviation media company. It cannot ship an image captioned "F-15 Eagle"
that is quietly an F-16. Provenance tells you which model drew the wrong aircraft; it does not
stop you publishing it.

The usual answer — generate a few, eyeball them, keep one — throws away the interesting part.
The attempts that failed, and *why* they failed, are exactly the evidence an editor needs when
someone asks "how do you know this is right?"

## The idea

Genblaze already links every run to its predecessor through `parent_run_id`. Normally that is a
version history.

**If the thing deciding whether to retry is a quality gate, the chain becomes an audit trail of
rejections.** Each link records what was attempted, what the reviewer objected to, and what
changed in response. The asset you finally publish arrives carrying the evidence of everything
discarded to get there.

Rejected attempts are never deleted. They are stored on B2 next to the kept one.

## How it works

```
subject + verified reference image
        |
        v
  [ LocalDiffusionProvider ]  SDXL + canny ControlNet, on your own GPU
        |
        v  asset + sha256
  [ Genblaze Pipeline ] --> ObjectStorageSink --> Backblaze B2
        |                                        asset + canonical manifest
        v
  [ vision critic ]  grades against the VERIFIED reference
        |
   passed? --yes--> KEEP
        |
        no
        |
        v
  map the objection to a concrete parameter change
        |
        v
  Pipeline().from_result(previous)   <-- child run, parent_run_id set
        |
        +--> back to the provider
```

The critic returns four hard gates plus an accuracy score:

| gate | meaning |
| --- | --- |
| `subject_correct` | is it actually the aircraft we asked for, unambiguously |
| `is_artwork` | did it drift photographic when we asked for illustration |
| `no_gibberish_text` | no invented lettering |
| `subject_fully_in_frame` | nothing cropped |

Each failure maps to a **specific lever**, not a reroll:

| objection | response |
| --- | --- |
| wrong/ambiguous subject | tighten reference conditioning (`--cn_scale`) |
| drifted photographic | raise style guidance |
| cropped | widen framing margin (`--margin`) |
| invented lettering | reseed under the server-side no-text template |
| below threshold only | raise sampler steps |

Three of the four objections move a **numeric generation lever** (`--cn_scale`, guidance,
`--margin`, steps) that is threaded all the way to the GPU. The fourth — invented lettering —
is already forbidden by the server-composed prompt, so a repeat is reseeded and recorded rather
than silently kept. Either way a retry that changes nothing is noise: every child run differs
from its parent — at minimum a fresh seed, usually a lever — in a way the lineage explains.

### Worked example (real run, threshold raised to 97 to force the loop)

```
#1 REJECTED acc=90 margin=0.12 steps=30  failed=[accuracy 90 < 97]
   response: below accuracy threshold -> raise sampler steps to 38
#2 REJECTED acc=80 margin=0.12 steps=38  failed=[subject_fully_in_frame]
   response: cropped -> widen framing margin to 0.18
#3 REJECTED acc=80 margin=0.18 steps=38  failed=[subject_fully_in_frame]

lineage: root -> 1d83b910 -> 78fdf363 -> 9e2d0b76
```

Note attempt #2 ran at `steps=38` and #3 at `margin=0.18` — the responses reached the GPU.

## What Genblaze does here

- `Pipeline` / `Step` orchestration for every attempt, so each one yields a canonical manifest
- `Pipeline().from_result(prev)` for the retry lineage — **the load-bearing feature**
- `ObjectStorageSink` + `S3StorageBackend.for_backblaze()` for durable, hashed asset storage
- `Manifest.verify()` to confirm hash integrity
- `run(raise_on_failure=True)` so a failed step can never read as a pass inside the gate
- **A new provider adapter.** Genblaze ships hosted providers; `LocalDiffusionProvider`
  (`SyncProvider`) adds local inference. That is not incidental: when the gate discards most
  attempts, paying a hosted provider per discarded attempt is precisely what pressures teams into
  shipping the first plausible output. Attempts on hardware you own cost nothing, so the gate can
  afford to be strict.

## What B2 does here

- **Assets** — every attempt, kept *and* rejected
- **Provenance manifests** — the canonical Genblaze manifest per run, content-hashed
- **The rejection ledger** — the full attempt history per subject
- Hierarchical keys (`genblaze/runs/<date>/<run_id>/...`) so a run is one prefix
- The bucket is **private**; the app hands out short-lived presigned GETs and never a credential

B2 is not a file dump here. The rejected attempts are the product — they are the evidence — and
they need to outlive the machine that made them.

## Providers and models

| role | provider | model |
| --- | --- | --- |
| image generation | `LocalDiffusionProvider` (this repo) | SDXL 1.0 + `controlnet-canny-sdxl-1.0` |
| quality critic | Ollama, local | `llava:7b` (vision) |
| orchestration + provenance | Genblaze | `genblaze-core` 0.3.8, `genblaze-s3` 0.3.6 |
| storage | Backblaze B2 | S3-compatible, `us-east-005` |

No hosted generation API is required to run this.

## Run it

```bash
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt

export B2_BUCKET=your-bucket
export B2_KEY_ID=...
export B2_APP_KEY=...
export B2_S3_ENDPOINT=https://s3.us-east-005.backblazeb2.com   # your bucket's region
# B2_REGION is derived from the endpoint if unset

./venv/bin/uvicorn hangar.app:app --host 127.0.0.1 --port 8460
```

Generation additionally needs an SDXL+ControlNet generator and an Ollama vision model:

```bash
export HANGAR_GEN_PY=/path/to/python          # a venv with diffusers + torch + CUDA
export HANGAR_GEN_CN=/path/to/image_gen_cn.py # SDXL + canny ControlNet CLI
export HANGAR_CRITIC_MODEL=llava:7b
export HANGAR_REF_DIR=/path/to/verified/reference/images
```

Reference images must be **verified public-domain** photographs of the subject. HANGAR refuses to
generate without one — accuracy is measured against it, so generating something unverifiable would
defeat the premise.

## API

| route | purpose |
| --- | --- |
| `GET /` | the UI |
| `GET /api/catalogue` | subjects, styles, capacity, bucket stats |
| `POST /api/generate` | start a gated run |
| `GET /api/job/{id}` | attempts, verdicts, lineage, presigned links |
| `GET /api/manifest/{id}/{n}` | the real manifest, fetched from B2 |
| `GET /healthz` | liveness |

## Notes on exposing this

The deployed instance is reachable over a Tailscale Funnel scoped to this port only. Because the
URL is public, the app is deliberately narrow: one generation at a time, an hourly cap, subjects
restricted to a fixed catalogue, prompts composed server-side from a template rather than accepted
raw, no path parameter reaching the filesystem, and no credential in any response.

## Limits, honestly

- The critic is a 7B vision model. It is a gate, not an expert; it catches wrong-aircraft and
  cropped-subject reliably, and is softer on fine markings.
- `Manifest.verify()` covers hash integrity in trusted storage. It is not adversarial provenance —
  pair with C2PA or a signer if you need that.
- One GPU, so runs are serialized. That is a deployment property, not a design limit.

MIT.
