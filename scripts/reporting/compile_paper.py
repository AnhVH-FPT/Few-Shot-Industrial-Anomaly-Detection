"""Compile research/paper/main.tex and report every problem.

    python scripts/reporting/compile_paper.py            # compile, list errors, undefined references and overfull boxes
    python scripts/reporting/compile_paper.py --render   # also write one PNG per page to outputs/paper_pages/ (needs pdftoppm)

Run scripts/reporting/paper_assets.py first if a result file or a table or figure definition has changed.
Exit code 1 if the number audit (scripts/reporting/audit_paper.py) fails, if LaTeX reports an error, an undefined reference or
citation, or if the paper exceeds 20 pages.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys

import _bootstrap  # noqa: F401

from fsiad.utils.paths import PAPER, PROJECT_ROOT

MAX_PAGES = 20


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    audit = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "reporting" / "audit_paper.py")], cwd=PROJECT_ROOT, check=False)
    tex = ["pdflatex", "-interaction=nonstopmode", "main.tex"]
    for cmd in (tex, ["bibtex", "main"], tex, tex, tex):
        subprocess.run(cmd, cwd=PAPER, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    log = (PAPER / "main.log").read_text(encoding="latin-1")
    pages = re.search(r"Output written on main\.pdf \((\d+) pages?", log)
    errors = re.findall(r"^!.*", log, re.M) + [x for x in re.findall(r".*undefined.*", log) if "Warning" in x]
    for x in errors + re.findall(r"^Overfull.*", log, re.M):
        print(x)
    n = int(pages.group(1)) if pages else 0
    print(f"{n} pages, {len(errors)} errors or undefined references, {log.count('Overfull')} overfull boxes")
    print(f"unfilled author placeholders: {(PAPER / 'author_info.tex').read_text(encoding='utf-8').count('fillin{') - 1}")
    if args.render and n:
        out = PROJECT_ROOT / "outputs" / "paper_pages"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        subprocess.run(["pdftoppm", "-r", "90", "-png", str(PAPER / "main.pdf"), str(out / "page")], check=True)
        print(f"pages in {out.relative_to(PROJECT_ROOT).as_posix()}")
    return int(bool(errors) or not 0 < n <= MAX_PAGES or audit.returncode != 0)


if __name__ == "__main__":
    sys.exit(main())
