"""Atomic I/O and resumable state."""
from __future__ import annotations

import pytest

from fsiad.utils.atomic_io import atomic_write_json, cleanup_stale_tmp, read_json
from fsiad.utils.checkpoint import ResumableState


def test_atomic_write_json_roundtrip_and_no_tmp_left(tmp_path):
    p = tmp_path / "a" / "b.json"
    atomic_write_json(p, {"x": 1})
    assert read_json(p) == {"x": 1}
    assert not list(tmp_path.rglob("*.tmp"))


def test_atomic_write_preserves_old_file_on_crash(tmp_path):
    from fsiad.utils.atomic_io import atomic_write

    p = tmp_path / "f.json"
    atomic_write_json(p, {"v": "old"})

    def boom(fh):
        fh.write('{"v": "partial')
        raise RuntimeError("simulated crash")

    with pytest.raises(RuntimeError):
        atomic_write(p, boom)
    assert read_json(p) == {"v": "old"}
    assert cleanup_stale_tmp(tmp_path) == 1


def test_resumable_state_skips_completed_units(tmp_path):
    p = tmp_path / "s.json"
    s = ResumableState(p, resume=True)
    s.mark_done("u1", {"n": 1})
    s2 = ResumableState(p, resume=True)
    assert s2.is_done("u1") and s2.info("u1") == {"n": 1}
    assert s2.pending(["u1", "u2"]) == ["u2"]
    s3 = ResumableState(p, resume=False)
    assert len(s3) == 0
