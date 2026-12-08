"""Copy the publishable part of the project into a separate folder for a public Git repository.

    python scripts/qa/export_code_package.py                                   # default target: ../Git Repo/fewshot-alarm-thresholds
    python scripts/qa/export_code_package.py --target "E:/Research/Git Repo/fewshot-alarm-thresholds"

Included: source code, scripts, configs, tests, fixed splits and manifests (no images), weight checksums, all result files,
the study plan with its fingerprints, and the release README (configs/release/README.md).
Excluded: datasets and weights (licenses), literature full texts and API caches (copyright), the manuscript (unpublished),
internal records (CLAUDE.md, HANDOVER.md, checklist, logs other than frozen_plans.json), secrets (.env), caches.
The target folder is rebuilt from scratch except for its .git directory. A MANIFEST.json lists every file with SHA-256.
The script refuses to finish if a copied text file contains an e-mail address, a Windows user path or an API-key pattern.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import re
import shutil
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401

from fsiad.utils.atomic_io import atomic_write_json, atomic_write_text
from fsiad.utils.paths import PROJECT_ROOT

DEFAULT_TARGET = PROJECT_ROOT.parent / "Git Repo" / "fewshot-alarm-thresholds"
INCLUDE = ["src", "scripts", "configs", "tests", "data/splits", "data/processed/manifests", "data/weights/SHA256SUMS.txt",
           "outputs/results", "requirements.txt", "requirements-lock.txt", "pytest.ini", ".env.example"]
RENAME = {
    "research/reports/phase1_literature_and_design/src/03_research_plan_and_preregistration.md": "study_plan/03_research_plan_and_preregistration.md",
    "research/reports/phase1_literature_and_design/03_research_plan_and_preregistration.docx": "study_plan/03_research_plan_and_preregistration.docx",
    "logs/system/frozen_plans.json": "study_plan/frozen_plans.json",
    "configs/release/README.md": "README.md",
}
EXCLUDE = ["__pycache__", "*.pyc", "*.tmp", ".env", "configs/release", "*.crdownload"]
GITIGNORE = """.env
__pycache__/
*.pyc
*.tmp
data/archives/
data/raw/
data/processed/visa_mvtec_layout/
data/weights/torch_hub/
data/weights/open_clip/
outputs/features/
outputs/checkpoints/
outputs/figures/
outputs/tables/
logs/
research/
"""
FORBIDDEN = [re.compile(p) for p in (r"[A-Za-z0-9._%+-]+@(?!example\.|users\.noreply)[A-Za-z0-9.-]+\.(com|org|edu|net|vn)\b",
                                       r"[A-Z]:\\\\?Users\\\\?", r"\bsk-[A-Za-z0-9]{20,}", r"(?i)api[_-]?key\s*[=:]\s*['\"][A-Za-z0-9]{16,}")]
TEXT = {".py", ".md", ".yaml", ".yml", ".txt", ".csv", ".json", ".ini", ".example", ".ps1", ".tex"}


def excluded(rel: str) -> bool:
    parts = rel.split("/")
    return any(fnmatch.fnmatch(p, pat) for p in parts for pat in EXCLUDE) or any(rel.startswith(pat + "/") for pat in EXCLUDE)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    args = ap.parse_args()
    tgt = args.target.resolve()
    if PROJECT_ROOT.resolve() in tgt.parents or tgt == PROJECT_ROOT.resolve():
        raise SystemExit("the target must lie outside the project folder")
    tgt.mkdir(parents=True, exist_ok=True)
    for p in tgt.iterdir():                       # rebuild, but keep the Git history
        if p.name != ".git":
            shutil.rmtree(p) if p.is_dir() else p.unlink()

    pairs: list[tuple[Path, str]] = []
    for item in INCLUDE:
        src = PROJECT_ROOT / item
        files = [src] if src.is_file() else sorted(x for x in src.rglob("*") if x.is_file())
        pairs += [(f, f.relative_to(PROJECT_ROOT).as_posix()) for f in files]
    pairs += [(PROJECT_ROOT / a, b) for a, b in RENAME.items()]
    pairs = [(f, r) for f, r in pairs if not excluded(f.relative_to(PROJECT_ROOT).as_posix()) or r in RENAME.values()]

    problems, manifest, big = [], {}, []
    for f, rel in pairs:
        if f.suffix.lower() in TEXT and f.stat().st_size < 50_000_000:
            t = f.read_text(encoding="utf-8", errors="ignore")
            problems += [f"{rel}: matches {p.pattern}" for p in FORBIDDEN if p.search(t)]
        if f.stat().st_size > 95_000_000:
            big.append(rel)
        out = tgt / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, out)
        manifest[rel] = {"sha256": sha256(out), "bytes": out.stat().st_size}
    atomic_write_text(tgt / ".gitignore", GITIGNORE)
    atomic_write_json(tgt / "MANIFEST.json", {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_files": len(manifest),
                                              "bytes": sum(z["bytes"] for z in manifest.values()), "files": manifest})
    size = sum(z["bytes"] for z in manifest.values()) / 1e6
    print(f"{len(manifest)} files, {size:.0f} MB -> {tgt}")
    for b in big:
        print(f"WARNING larger than 95 MB (GitHub limit 100 MB): {b}")
    for p in problems:
        print("FAIL", p)
    return int(bool(problems or big))


if __name__ == "__main__":
    sys.exit(main())
