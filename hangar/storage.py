"""B2 storage sink. Credentials come from the environment - never the repo.

B2_BUCKET, B2_KEY_ID, B2_APP_KEY. If the bucket is unset we fall back to a local
directory so the pipeline is runnable (and testable) with no cloud account, but the
manifest then carries local URLs and will not satisfy Manifest.verify() hashing of
remote bytes - which is exactly why the real entry runs on B2.
"""
from __future__ import annotations

import os
import pathlib


def build_sink():
    """Return (sink, description). sink is None when running locally."""
    bucket = os.environ.get("B2_BUCKET")
    if not bucket:
        local = pathlib.Path(os.environ.get("HANGAR_LOCAL_DIR", str(pathlib.Path.home() / "hangar" / "_local_assets")))
        local.mkdir(parents=True, exist_ok=True)
        return None, "LOCAL ONLY (%s) - set B2_BUCKET/B2_KEY_ID/B2_APP_KEY for durable B2 storage" % local

    from genblaze_core import KeyStrategy, ObjectStorageSink
    from genblaze_s3 import S3StorageBackend

    # B2 buckets are region-pinned and for_backblaze() verifies it up front. Derive the
    # region from the s3 endpoint when B2_REGION is not set explicitly, so a fresh clone
    # works from the two credentials alone.
    region = os.environ.get("B2_REGION")
    if not region:
        ep = os.environ.get("B2_S3_ENDPOINT", "")
        host = ep.split("//")[-1]
        if host.startswith("s3.") and ".backblazeb2.com" in host:
            region = host[len("s3."):].split(".backblazeb2.com")[0] or None
    backend = (S3StorageBackend.for_backblaze(bucket, region=region) if region
               else S3StorageBackend.for_backblaze(bucket))
    sink = ObjectStorageSink(backend, key_strategy=KeyStrategy.HIERARCHICAL)
    return sink, "Backblaze B2 bucket %r region %s (hierarchical keys)" % (bucket, region or "auto")
