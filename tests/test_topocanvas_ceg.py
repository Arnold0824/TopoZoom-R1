"""Zero-GPU unit tests for TopoCanvas multi-region zooming, prompts, and CEG-GRPO math."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

from topozoom.ceg_metric import (
    CEGRewardConfig,
    compute_ceg_grpo_reward,
    compute_delta_ceg_from_logprobs,
    summarize_ceg_diagnostics,
)
from topozoom.prompts import (
    build_single_zoom_round0_prompt,
    build_topocanvas_round0_prompt,
    build_topocanvas_round1_prompt,
    extract_explicit_pixel_boxes,
    question_mentions_pixel_box,
)
from topozoom.topocanvas import (
    TopoCanvasSession,
    clamp_and_validate_box,
    compose_sub_box,
    norm_box_to_pixels,
    parse_zoom_action,
)


def _make_high_freq_synthetic_image(w: int = 4096, h: int = 4096) -> Image.Image:
    """Create a synthetic UHR remote-sensing-like image with high-frequency stripes."""
    rng = np.random.default_rng(20261227)
    arr = rng.integers(60, 110, size=(h, w, 3), dtype=np.uint8)
    y0, y1 = int(0.4 * h), int(0.5 * h)
    x0, x1 = int(0.4 * w), int(0.5 * w)
    patch = arr[y0:y1, x0:x1]
    patch[:, ::4, :] = 250
    patch[:, 2::4, :] = 10
    return Image.fromarray(arr, mode="RGB")


def _high_freq_energy(img: Image.Image) -> float:
    g = np.asarray(img.convert("L"), dtype=np.float32)
    dx = np.abs(np.diff(g, axis=1)).mean()
    dy = np.abs(np.diff(g, axis=0)).mean()
    return float(dx + dy)


def test_box_sanitization_and_pixel_mapping() -> None:
    assert clamp_and_validate_box([900, 1200, 100, -50]) == (100, 0, 900, 1000)
    assert clamp_and_validate_box([0.1, 0.2, 0.5, 0.8]) == (100, 200, 500, 800)
    x1, y1, x2, y2 = clamp_and_validate_box([500, 500, 500, 500], min_norm_span=20)
    assert (x2 - x1) >= 20 and (y2 - y1) >= 20
    assert norm_box_to_pixels((100, 200, 500, 800), 8500, 8500) == (850, 1700, 4250, 6800)
    with pytest.raises(ValueError):
        clamp_and_validate_box([float("nan"), 0, 100, 100])


def test_compose_sub_box_exact_second_order_drilldown() -> None:
    parent = (200, 400, 600, 800)
    composed = compose_sub_box(parent, [250, 500, 750, 1000])
    assert composed == (300, 600, 500, 800)


def test_topocanvas_lossless_vs_counterfactual_blur_equivalence() -> None:
    img = _make_high_freq_synthetic_image(4096, 4096)
    sess = TopoCanvasSession(img, global_max_side=512, crop_max_side=512, crop_min_side=256)

    obs = sess.zoom_multi([[400, 400, 500, 500], [100, 100, 300, 300]])
    assert len(obs.records) == 2
    assert obs.minimap is not None

    rec0 = obs.records[0]
    blur0 = sess.render_counterfactual_blur(rec0)
    assert blur0.size == rec0.image.size
    hf_orig = _high_freq_energy(rec0.image)
    hf_blur = _high_freq_energy(blur0)
    assert hf_orig > hf_blur * 1.8

    # Elongated sliver box must satisfy >= 56px minimum patch floor on both sides
    sliver_obs = sess.zoom_multi([[0, 500, 1000, 505]])
    sw, sh = sliver_obs.records[0].raw_crop_no_header.size
    assert sw >= 56 and sh >= 56

    # Second-order drill-down into original 4096x4096 image
    deep_obs = sess.zoom_deep("R1", [200, 200, 800, 800])
    assert len(deep_obs.records) == 1
    assert deep_obs.records[0].norm_box == (420, 420, 480, 480)
    assert deep_obs.records[0].raw_size == (246, 246)


def test_topocanvas_bitemporal_sync_and_scan_grid() -> None:
    img1 = _make_high_freq_synthetic_image(2048, 2048)
    img2 = _make_high_freq_synthetic_image(2048, 2048)
    sess = TopoCanvasSession([img1, img2], global_max_side=512, crop_max_side=448)

    obs = sess.zoom_multi([[100, 100, 400, 400]])
    assert len(obs.records) == 2
    assert [r.image_idx for r in obs.records] == [0, 1]
    assert obs.records[0].norm_box == obs.records[1].norm_box

    grid_obs = sess.scan_grid("NW", rows=2, cols=2, overlap=0.05)
    assert len(grid_obs.records) == 4
    assert grid_obs.records[0].norm_box[0] == 0
    assert grid_obs.records[0].norm_box[2] > 250


def test_parse_zoom_actions_and_coordinate_separation() -> None:
    act1, st1 = parse_zoom_action(
        'Inspect both regions.\n<tool_call>{"action": "zoom_multi", "boxes": [[10, 20, 300, 400], [500, 500, 900, 900]]}</tool_call>'
    )
    assert st1 == "valid" and act1 is not None and act1.primitive == "zoom_multi" and len(act1.boxes) == 2

    act2, st2 = parse_zoom_action(
        '```json\n{"action": "scan_grid", "quadrant": "SE", "rows": 2, "cols": 2}\n```'
    )
    assert st2 == "valid" and act2 is not None and act2.primitive == "scan_grid" and act2.quadrant == "SE"

    act3, st3 = parse_zoom_action(
        '<tool_call>{"action": "zoom_deep", "region_id": "R2", "box": [100, 100, 600, 600]}</tool_call>'
    )
    assert st3 == "valid" and act3 is not None and act3.primitive == "zoom_deep" and act3.region_id == "R2"

    act4, st4 = parse_zoom_action("The scene is clearly urban residential. <answer>C</answer>")
    assert st4 == "no_tool" and act4 is None

    act5, st5 = parse_zoom_action(
        '<tool_call>{"action": "zoom_multi", "pixel_boxes": [[894, 2080, 935, 2137]]}</tool_call>'
    )
    assert st5 == "valid" and act5 is not None and act5.pixel_boxes == [(894, 2080, 935, 2137)]
    img_uhr = _make_high_freq_synthetic_image(4096, 4096)
    sess = TopoCanvasSession(img_uhr, global_max_side=512, crop_max_side=512, crop_min_side=256)
    obs_multi = sess.execute_action(act5, include_minimap=True, allow_multi=True)
    obs_single = sess.execute_action(act5, include_minimap=False, allow_multi=False)
    assert len(obs_multi.records) == 2 and obs_multi.minimap is not None
    assert len(obs_single.records) == 1 and obs_single.minimap is None

    # Grid coordinates placed inside pixel_boxes on non-pixel queries map to [0..1000] grid space
    act6, st6 = parse_zoom_action(
        '<tool_call>{"action": "zoom_multi", "pixel_boxes": [[0, 0, 200, 200]]}</tool_call>',
        question_has_pixel_coords=False,
    )
    assert st6 == "valid" and act6 is not None and not act6.pixel_boxes and act6.boxes == [(0, 0, 200, 200)]

    # Function-call fallback and JSONC comment stripping
    act7, st7 = parse_zoom_action("zoom_multi([3482, 4109, 3527, 4152])", question_has_pixel_coords=True)
    assert st7 == "valid" and act7 is not None and act7.pixel_boxes == [(3482, 4109, 3527, 4152)]

    act8, st8 = parse_zoom_action(
        '```json\n{\n  "action": "zoom_multi",\n  "boxes": [\n    [470, 100, 600, 220],  // Tight box\n    [350, 80, 650, 300]    // Context\n  ]\n}\n```',
        question_has_pixel_coords=False,
    )
    assert st8 == "valid" and act8 is not None and len(act8.boxes) == 2 and act8.boxes[0] == (470, 100, 600, 220)


def test_degenerate_full_frame_zoom_upgrades_to_scan_grid() -> None:
    im = Image.new("RGB", (3000, 3000), (40, 80, 60))
    sess = TopoCanvasSession([im], global_max_side=980, crop_max_side=560, draw_grid=True)
    act, st = parse_zoom_action('<tool_call>{"action": "zoom_multi", "boxes": [[0, 0, 1000, 1000]]}</tool_call>')
    assert st == "valid" and act is not None
    obs = sess.execute_action(act, include_minimap=False, allow_multi=True)
    assert obs.primitive == "scan_grid"
    assert len(obs.records) == 4


def test_prompt_routing_and_pixel_box_detection() -> None:
    opts = [
        "(A) [100, 100, 300, 300]",
        "(B) [1200, 200, 1400, 400]",
        "(C) [500, 1500, 700, 1700]",
        "(D) [1600, 1600, 1800, 1800]",
    ]
    assert question_mentions_pixel_box("Which bounding box locates a roundabout?", opts) is True
    assert len(extract_explicit_pixel_boxes("Which bounding box locates a roundabout?", opts)) == 4

    prompt_px = build_topocanvas_round0_prompt(
        {"question": "Which bounding box locates a roundabout?", "multi-choice options": opts, "category": "object_grounding"},
        [(2000, 2000)],
        allow_direct_answer=True,
    )
    assert "pixel_boxes" in prompt_px

    doc_oluc = {
        "question": "What types of land use appear in this image?",
        "multi-choice options": ["(A) Farmland", "(B) Forest", "(C) Water", "(D) Urban"],
        "category": "Land use classification/Overall Land use classification",
        "is_multi_option": True,
    }
    prompt_oluc = build_topocanvas_round0_prompt(doc_oluc, [(4000, 4000)], allow_direct_answer=True)
    assert "Zoom Selection ONLY" in prompt_oluc and "scan_grid" in prompt_oluc

    prompt_r1 = build_topocanvas_round1_prompt(doc_oluc, "Grid summary", allow_deep_zoom=False)
    assert "verify EACH candidate option independently" in prompt_r1

    doc_reas = {
        "question": "If urban expansion continues, what is the most likely environmental impact?",
        "multi-choice options": ["(A) X", "(B) Y", "(C) Z", "(D) W"],
        "category": "multitrun-future_prediction",
        "is_multi_option": False,
    }
    prompt_reas = build_topocanvas_round0_prompt(doc_reas, [(4000, 4000)], allow_direct_answer=True)
    assert "Adaptive Decision" in prompt_reas

    prompt_single = build_single_zoom_round0_prompt(doc_reas, [(4000, 4000)])
    assert "zoom_single" in prompt_single


def test_ceg_reward_and_diagnostics() -> None:
    cfg = CEGRewardConfig(alpha_fmt=0.15, alpha_evid=0.50, delta_margin=0.05, tau_scale=0.50, lambda_cost=0.02)
    r_genuine = compute_ceg_grpo_reward(1.0, 1.0, delta_ceg=1.0, k_tokens_cost=1.0, cfg=cfg)
    r_lucky = compute_ceg_grpo_reward(1.0, 1.0, delta_ceg=-0.1, k_tokens_cost=1.0, cfg=cfg)
    r_direct = compute_ceg_grpo_reward(1.0, 1.0, delta_ceg=0.0, k_tokens_cost=0.0, cfg=cfg)
    assert r_genuine["r_evid_term"] > 0.45
    assert r_lucky["r_evid_term"] == 0.0
    assert r_genuine["total_reward"] > r_direct["total_reward"] > r_lucky["total_reward"]

    assert math.isclose(compute_delta_ceg_from_logprobs(-0.2, -1.5), 1.3)
    diag = summarize_ceg_diagnostics([-0.2, 0.0, 0.04, 0.5, 1.2])
    assert diag["n"] == 5
    assert diag["frac_lucky_guess_le_0p05"] == 60.0
    assert diag["frac_strong_visual_evid_ge_0p30"] == 40.0


def test_sequence_target_logprob_analytical() -> None:
    torch = pytest.importorskip("torch")
    from topozoom.ceg_metric import sequence_target_logprob_from_logits

    logits = torch.zeros((1, 5, 5), dtype=torch.float32)
    logits[0, 3, 4] = 10.0
    sum_lp, geom_p = sequence_target_logprob_from_logits(logits, [2, 4], prompt_len=3)
    expected_lp0 = -math.log(5.0)
    expected_lp1 = 10.0 - math.log(math.exp(10.0) + 4.0)
    assert math.isclose(sum_lp, expected_lp0 + expected_lp1, rel_tol=1e-5)
    assert math.isclose(geom_p, math.exp(0.5 * (expected_lp0 + expected_lp1)), rel_tol=1e-5)
