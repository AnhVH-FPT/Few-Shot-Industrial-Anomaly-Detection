"""Make ``src/`` and the other script folders importable when a script is run from the repository root."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in [ROOT / "src", *sorted(x for x in (ROOT / "scripts").iterdir() if x.is_dir())]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
