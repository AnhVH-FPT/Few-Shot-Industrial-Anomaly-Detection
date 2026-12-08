"""Download MVTec AD 2 (CC BY-NC-SA 4.0) from the publisher's server to data/archives/mvtec_ad_2/.

Downloaded with PI permission (chat, 2026-12-07; plan v6, Section 12). The archive is kept untouched. A partial file is
continued with HTTP range requests, and the server's ETag is checked so that two different files are never joined.

Usage (from repository root):
    python scripts/data/download_mvtec_ad_2.py --auto-resume
"""
from __future__ import annotations

import argparse
import os
import time
import urllib.error
import urllib.request

import _bootstrap  # noqa: F401

from fsiad.data.splits import file_sha256
from fsiad.utils.atomic_io import atomic_write_json, atomic_write_text, read_json
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import DATA_ARCHIVES

URL = "https://mvtec-datasets.com/datasets/mvtec_ad2/mvtec_ad_2.tar.gz"
DEST = DATA_ARCHIVES / "mvtec_ad_2"
HEADERS = {"User-Agent": "fsiad-research-client"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--auto-resume", action="store_true")
    args = ap.parse_args()
    log = get_logger("download_mvtec_ad_2")
    DEST.mkdir(parents=True, exist_ok=True)
    out, part, meta = DEST / "mvtec_ad_2.tar.gz", DEST / "mvtec_ad_2.tar.gz.tmp", DEST / "source.json"
    with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD", headers=HEADERS), timeout=60) as r:
        size, etag = int(r.headers["Content-Length"]), r.headers["ETag"]
        info = {"url": URL, "bytes": size, "etag": etag, "last_modified": r.headers["Last-Modified"], "license": "CC BY-NC-SA 4.0"}
    if not out.exists():
        old = read_json(meta, default=None)
        if part.exists() and (not args.auto_resume or not old or old["etag"] != etag):
            part.unlink()
        atomic_write_json(meta, info)
        failures, logged = 0, 0.0
        while (have := part.stat().st_size if part.exists() else 0) < size:
            try:
                req = urllib.request.Request(URL, headers={**HEADERS, "Range": f"bytes={have}-", "If-Match": etag})
                with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab") as fh:
                    if r.status != 206:
                        raise SystemExit(f"server ignored the range request (HTTP {r.status})")
                    while chunk := r.read(1 << 22):
                        fh.write(chunk)
                        have += len(chunk)
                        failures = 0
                        if time.time() - logged > 60:
                            log.info(f"{have / 1e9:.2f} / {size / 1e9:.2f} GB")
                            logged = time.time()
                    fh.flush()
                    os.fsync(fh.fileno())
            except (urllib.error.URLError, OSError) as e:
                failures += 1
                log.warning(f"connection problem ({e}); attempt {failures}")
                if failures >= 10:
                    raise
                time.sleep(min(60, 5 * failures))
        if part.stat().st_size != size:
            raise SystemExit(f"size mismatch: {part.stat().st_size} != {size}")
        os.replace(part, out)
    digest = file_sha256(out)
    atomic_write_text(DEST / "SHA256SUMS.txt", f"{digest}  mvtec_ad_2.tar.gz\n")
    log.info(f"MVTec AD 2 archive complete: {size} bytes, sha256 {digest}")


if __name__ == "__main__":
    main()
