"""Read-side: what is in the bucket, and safe links into it.

The bucket is PRIVATE. Judges still have to open an asset and read a manifest, so every
outbound link is a short-lived presigned GET. Nothing here returns a credential, and no
caller-supplied string is ever turned into an object key - keys are only ever recovered
from URLs this app itself produced.
"""
from __future__ import annotations

import functools
import json
import os

PRESIGN_TTL = int(os.environ.get("HANGAR_PRESIGN_TTL", "3600"))


def _region():
    r = os.environ.get("B2_REGION")
    if r:
        return r
    host = os.environ.get("B2_S3_ENDPOINT", "").split("//")[-1]
    if host.startswith("s3.") and ".backblazeb2.com" in host:
        return host[len("s3."):].split(".backblazeb2.com")[0] or None
    return None


@functools.lru_cache(maxsize=1)
def _client():
    """B2 presigned URLs are region- and signature-version-sensitive. Without an explicit
    region boto3 signs as its default and every presigned link comes back 401 - which looks
    exactly like a permissions problem and is not."""
    import boto3
    from botocore.config import Config
    return boto3.client("s3", endpoint_url=os.environ["B2_S3_ENDPOINT"],
                        region_name=_region(),
                        aws_access_key_id=os.environ["B2_KEY_ID"],
                        aws_secret_access_key=os.environ["B2_APP_KEY"],
                        config=Config(signature_version="s3v4",
                                      s3={"addressing_style": "path"}))


def _bucket():
    return os.environ["B2_BUCKET"]


def key_from_url(url):
    """Recover an object key from a URL we generated; None for anything else."""
    if not url:
        return None
    marker = "/%s/" % _bucket()
    i = url.find(marker)
    if i < 0:
        return None
    return url[i + len(marker):].split("?")[0] or None


def presign(url_or_key):
    key = url_or_key if (url_or_key and not str(url_or_key).startswith("http")) \
        else key_from_url(url_or_key)
    if not key:
        return None
    try:
        return _client().generate_presigned_url(
            "get_object", Params={"Bucket": _bucket(), "Key": key}, ExpiresIn=PRESIGN_TTL)
    except Exception:
        return None


def fetch_manifest(url):
    key = key_from_url(url)
    if not key:
        return None
    try:
        raw = _client().get_object(Bucket=_bucket(), Key=key)["Body"].read()
        return json.loads(raw)
    except Exception:
        return None


def bucket_stats():
    try:
        r = _client().list_objects_v2(Bucket=_bucket())
        objs = r.get("Contents", [])
        runs = {o["Key"].split("/")[3] for o in objs if len(o["Key"].split("/")) > 3}
        return {"bucket": _bucket(), "objects": len(objs), "runs": len(runs),
                "bytes": sum(o["Size"] for o in objs)}
    except Exception as exc:
        return {"error": str(exc)[:120]}
