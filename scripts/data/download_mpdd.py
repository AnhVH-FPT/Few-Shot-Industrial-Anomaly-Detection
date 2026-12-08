"""Download MPDD (CC BY-NC-SA 4.0) from the authors' public SharePoint share (link in github.com/stepanje/MPDD).

Downloaded with PI permission (chat, 2026-12-02). Files are stored untouched under data/archives/mpdd/MPDD/ and a
SHA-256 list is written next to them. Resumable: existing files with the expected size are skipped.

Usage (from repository root):
    python scripts/data/download_mpdd.py --auto-resume
"""
from __future__ import annotations

import argparse
import hashlib
import http.cookiejar
import json
import os
import urllib.parse
import urllib.request

import _bootstrap  # noqa: F401
from fsiad.utils.logging_utils import get_logger
from fsiad.utils.paths import DATA_ARCHIVES

SHARE = ("https://vutbr-my.sharepoint.com/:f:/g/personal/xjezek16_vutbr_cz/"
         "EhHS_ufVigxDo3MC6Lweau0BVMuoCmhMZj6ddamiQ7-FnA?e=oHKCxI")
SITE = "https://vutbr-my.sharepoint.com/personal/xjezek16_vutbr_cz"
ROOT = "/personal/xjezek16_vutbr_cz/Documents/MPDD"
DEST = DATA_ARCHIVES / "mpdd"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto-resume", action="store_true")
    ap.parse_args()
    log = get_logger("download_mpdd")
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    opener.addheaders = [("User-Agent", "fsiad-research-client")]
    opener.open(SHARE).read()

    def api(folder: str) -> dict:
        q = urllib.parse.quote(folder.replace("'", "''"))
        url = f"{SITE}/_api/web/GetFolderByServerRelativeUrl('{q}')?$expand=Files,Folders"
        req = urllib.request.Request(url, headers={"Accept": "application/json;odata=nometadata"})
        return json.loads(opener.open(req).read())

    records, stack = [], [ROOT]
    while stack:
        folder = stack.pop()
        info = api(folder)
        stack += [f["ServerRelativeUrl"] for f in info["Folders"]]
        for f in info["Files"]:
            rel = f["ServerRelativeUrl"][len(ROOT) + 1:]
            out = DEST / "MPDD" / rel
            size = int(f["Length"])
            if not (out.exists() and out.stat().st_size == size):
                out.parent.mkdir(parents=True, exist_ok=True)
                q = urllib.parse.quote(f["ServerRelativeUrl"])
                data = opener.open(f"{SITE}/_api/web/GetFileByServerRelativeUrl('{q}')/$value").read()
                if len(data) != size:
                    raise IOError(f"size mismatch for {rel}: {len(data)} != {size}")
                tmp = out.with_suffix(out.suffix + ".tmp")
                with open(tmp, "wb") as fh:
                    fh.write(data); fh.flush(); os.fsync(fh.fileno())
                os.replace(tmp, out)
            records.append((rel, size))
        log.info(f"{folder}: {len(records)} files so far")
    lines = []
    for rel, _ in sorted(records):
        lines.append(f"{hashlib.sha256((DEST / 'MPDD' / rel).read_bytes()).hexdigest()}  MPDD/{rel}")
    (DEST / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info(f"MPDD: {len(records)} files, {sum(s for _, s in records) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
