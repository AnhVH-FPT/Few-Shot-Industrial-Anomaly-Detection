"""The frozen research plan must match its recorded SHA-256 fingerprints."""
from __future__ import annotations

import pytest

from fsiad.data.splits import file_sha256
from fsiad.utils.atomic_io import read_json
from fsiad.utils.paths import FROZEN_PLANS, PROJECT_ROOT, phase_src

FROZEN = FROZEN_PLANS
NAME = "03_research_plan_and_preregistration"


@pytest.fixture(scope="module")
def latest():
    state = read_json(FROZEN)
    if not state or NAME not in state.get("plans", {}):
        pytest.skip("plan not frozen yet")
    return state["plans"][NAME]["versions"][-1]


def test_fingerprints_match(latest):
    for key, path in (("source_sha256", latest["source"]), ("resolved_sha256", latest["resolved"]),
                      ("docx_sha256", latest["docx"])):
        assert file_sha256(PROJECT_ROOT / path) == latest[key], path


def test_plan_contains_preregistered_elements():
    txt = (phase_src(1) / f"{NAME}.md").read_text(encoding="utf-8")
    for token in ("H1", "H2", "H3", "H4", "H5", "Holm", "Wilcoxon", "GO if", "NO-GO", "Cross-dataset proxy rule",
                  "s_cal(p; m⋆)", "K = 1", "[UNVERIFIED / PENDING EXECUTION]"):
        assert token in txt, token
