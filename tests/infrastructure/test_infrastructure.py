"""Atomic I/O, resumable state, metrics and report rendering."""
from __future__ import annotations

import json

import numpy as np
import pytest

from fsiad.evaluation.metrics import aupro, image_metrics, pixel_auroc
from fsiad.literature.pipeline import dedup, norm_title
from fsiad.reporting.docx_builder import cite_keys_in, render_markdown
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


def test_image_and_pixel_metrics_perfect_separation():
    m = image_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["image_auroc"] == 1.0 and m["image_ap"] == 1.0 and m["image_f1_max"] == pytest.approx(1.0)
    masks = np.zeros((2, 8, 8), dtype=np.uint8)
    masks[1, 2:4, 2:4] = 1
    maps = masks.astype(np.float32) + 0.01 * np.random.default_rng(0).random(masks.shape)
    assert pixel_auroc(masks, maps) == 1.0


def test_aupro_perfect_and_random():
    rng = np.random.default_rng(0)
    masks = np.zeros((4, 32, 32), dtype=np.uint8)
    masks[0, 5:10, 5:10] = 1
    masks[1, 20:30, 3:6] = 1
    perfect = masks.astype(np.float32) + 1e-3 * rng.random(masks.shape)
    assert aupro(masks, perfect) > 0.99
    rand = rng.random(masks.shape).astype(np.float32)
    assert aupro(masks, rand) < 0.3  # chance-level PRO integrated to FPR=0.3 is ~0.15


def test_dedup_three_tiers():
    base = {"authors": ["A B"], "year": 2024, "venue": "", "abstract": "", "citations": 1, "url": "", "pdf_url": "", "query": "q"}
    recs = [
        {**base, "source": "crossref", "title": "Paper One", "doi": "10.1/x", "arxiv_id": ""},
        {**base, "source": "openalex", "title": "Paper One (journal version)", "doi": "10.1/x", "arxiv_id": "2401.00001"},
        {**base, "source": "arxiv", "title": "Paper one: preprint", "doi": "", "arxiv_id": "2401.00001"},
        {**base, "source": "huggingface", "title": "A Completely Different Long Title", "doi": "", "arxiv_id": ""},
        {**base, "source": "semantic_scholar", "title": "A completely different long title!", "doi": "", "arxiv_id": ""},
    ]
    works, stats = dedup(recs)
    assert stats["unique_works"] == 2
    assert stats["merges_by_tier"] == {"doi": 1, "arxiv": 1, "title": 1}
    assert norm_title("A completely different long title!") == "a completely different long title"


def test_markdown_renderer_and_cite_detection(tmp_path):
    md = "# H1\n\nText with **bold** and [@key1; @key2].\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n- item\n"
    assert cite_keys_in(md) == ["key1", "key2"]
    out = render_markdown(md, tmp_path / "x.docx", title="T", cite_fmt=lambda ks: "(" + ", ".join(ks) + ")")
    from docx import Document

    d = Document(out)
    assert any("key1, key2" in p.text for p in d.paragraphs)
    assert len(d.tables) == 1
