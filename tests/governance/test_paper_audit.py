"""The number audit of the manuscript (task 5.2) passes, and it rejects typed results and unsupported worded claims."""
from __future__ import annotations

import importlib.util
import sys

import pytest

from fsiad.utils.paths import PAPER, PROJECT_ROOT

SCRIPT = PROJECT_ROOT / "scripts" / "reporting" / "audit_paper.py"
pytestmark = pytest.mark.skipif(not (PAPER / "generated" / "values.json").exists(), reason="paper values not generated")


@pytest.fixture(scope="module")
def audit_mod():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("audit_paper", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def source() -> str:
    return (PAPER / "main.tex").read_text(encoding="utf-8")


def test_manuscript_passes(audit_mod, source):
    res = audit_mod.audit(source)
    assert res["passed"], res["problems"]
    assert res["macros_used"] > 100


def test_typed_result_is_rejected(audit_mod, source):
    bad = source.replace(r"\section{Limitations}", r"\section{Limitations}The mean FAR was 7.3 points lower. ", 1)
    assert any("unsourced number '7.3'" in p for p in audit_mod.audit(bad)["problems"])


def test_reworded_claim_is_reported(audit_mod, source):
    bad = source.replace("find two differences among 16", "find three differences among 16", 1)
    problems = audit_mod.audit(bad)["problems"]
    assert any("claim no longer in the text" in p for p in problems)


def test_undefined_key_is_rejected(audit_mod, source):
    bad = source.replace(r"\R{rule.cells}", r"\R{rule.cells.typo}", 1)
    assert any("undefined result key: rule.cells.typo" in p for p in audit_mod.audit(bad)["problems"])
