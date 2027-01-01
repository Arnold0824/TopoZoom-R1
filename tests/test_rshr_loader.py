"""Zero-GPU unit tests for zero-disk-cache PyArrowRSHRDataset and RSHR MCQ prompt formatting."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from topozoom.prompts import build_topocanvas_round0_prompt
from topozoom.rshr_loader import PyArrowRSHRDataset, format_rshr_bare_prompt
from topozoom.topocanvas import TopoCanvasSession, parse_zoom_action


def _png_bytes(w: int, h: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def test_pyarrow_rshr_dataset_multi_image_and_metadata(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    b1 = _png_bytes(32, 24, (255, 0, 0))
    b2 = _png_bytes(16, 16, (0, 255, 0))

    tbl = pa.table(
        {
            "id": [0, 1],
            "turn_id": [None, 2],
            "category": ["anomaly_detection", "multi_region_join_contrast"],
            "question": ["What is wrong?", "Compare region 1 and 2."],
            "answer": ["B", "AC"],
            "option_a": ["optA", "mA"],
            "option_b": ["optB", "mB"],
            "option_c": ["optC", "mC"],
            "option_d": ["optD", "mD"],
            "options": [
                json.dumps({"A": "optA", "B": "optB", "C": "optC", "D": "optD"}),
                json.dumps({"A": "mA", "B": "mB", "C": "mC", "D": "mD"}),
            ],
            "image_1_path": ["images/s0.png", "images/s1.png"],
            "image_1": [{"bytes": b1, "path": "s0.png"}, {"bytes": b1, "path": "s1.png"}],
            "image_2": [None, {"bytes": b2, "path": "s1_2.png"}],
            "image_3": [None, None],
        }
    )
    pq.write_table(tbl, data_dir / "test-00000-of-00001.parquet")

    ds = PyArrowRSHRDataset(tmp_path, max_cached_shards=1)
    assert len(ds) == 2
    assert ds.items_meta[0]["sample_id"] == "rshr_0_0"
    assert ds.items_meta[0]["is_multi_option"] is False
    assert ds.items_meta[1]["sample_id"] == "rshr_1_2"
    # Zero gt-peeking invariant: loader must not inspect answer length at inference
    assert ds.items_meta[1]["is_multi_option"] is False

    row0 = ds[0]
    assert row0["image_1"].size == (32, 24)
    assert row0["image_2"] is None

    row1 = ds[1]
    assert row1["image_1"].size == (32, 24)
    assert row1["image_2"].size == (16, 16)
    assert row1["image_3"] is None


def test_format_rshr_bare_prompt_single_and_multi() -> None:
    p_single = format_rshr_bare_prompt("Q1?", {"A": "foo", "B": "bar"}, is_multi_option=False)
    assert "(A) foo" in p_single and "The answer is:" in p_single
    p_multi = format_rshr_bare_prompt("Q2?", {"A": "foo", "B": "bar"}, is_multi_option=True)
    assert "more than one correct option" in p_multi and "The answer(s) is(are):" in p_multi


def test_multi_image_candidate_pixel_boxes_and_counting_scan() -> None:
    im1 = Image.new("RGB", (2000, 2000), (10, 20, 30))
    im2 = Image.new("RGB", (2000, 2000), (40, 50, 60))
    im3 = Image.new("RGB", (2000, 2000), (70, 80, 90))
    sess3 = TopoCanvasSession([im1, im2, im3], global_max_side=512, draw_grid=True)
    act3, st3 = parse_zoom_action(
        '<tool_call>{"action": "zoom_multi", "pixel_boxes": [[100,100,300,300],[400,400,600,600],[800,800,1000,1000]], "image_indices": [0,1,2]}</tool_call>',
        question_has_pixel_coords=True,
    )
    assert st3 == "valid" and act3 is not None
    obs3 = sess3.execute_action(act3, include_minimap=False, allow_multi=True)
    assert len(obs3.records) == 3 and [r.image_idx for r in obs3.records] == [0, 1, 2]

    prompt_cnt = build_topocanvas_round0_prompt(
        {"question": "How many airplanes are in the image?", "multi-choice options": ["(A) 1", "(B) 5"], "category": "object_counting"},
        [(4000, 4000)],
        allow_direct_answer=True,
    )
    assert "scan_grid" in prompt_cnt and "Zoom Selection ONLY" in prompt_cnt
