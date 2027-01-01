#!/usr/bin/env python3
"""Zero-data, zero-GPU end-to-end synthetic smoke test for TopoZoom-R1.

Exercises the complete core stack on synthetic ultra-high-resolution dummy imagery:
  1. TopoCanvas coordinate-indexed grid rendering, multi-region lossless zooming,
     explicit pixel-box dual-scale crops, 2x2 overlapping scan_grid, and pixel-matched
     counterfactual blur generation (verifying high-frequency detail recovery).
  2. Counterfactual Evidence Gain (Delta_CEG) and CEG-GRPO composite reward ordering.
  3. Upfront option probability normalization, Shannon predictive entropy, exact
     Clopper-Pearson + Bonferroni Selective Guaranteed Risk (SGR) calibration, exact
     Marginal Conformal Risk Control (CRC), out-of-sample risk-coverage evaluation,
     and multi-view weighted pooling.
  4. Official XLRS-Bench-lite protocol extraction/aggregation and zero-disk-cache
     PyArrow RSHR shard loading in a temporary directory.

Usage:
  python3 scripts/run_synthetic_smoke.py --synthetic
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from topozoom.calib_stop import (  # noqa: E402
    aggregate_ceg_weighted_votes,
    calibrate_marginal_crc_abstention,
    calibrate_sgr_abstention,
    choice_distribution_from_logprobs,
    jitter_boxes_for_view,
    predictive_entropy,
    risk_coverage_curve,
)
from topozoom.ceg_metric import (  # noqa: E402
    CEGRewardConfig,
    compute_ceg_grpo_reward,
    compute_delta_ceg_from_logprobs,
    summarize_ceg_diagnostics,
)
from topozoom.eval_protocol import (  # noqa: E402
    TASK_PAIRS,
    aggregate_xlrs_results,
    extract_answer_from_response,
    score_prediction,
)
from topozoom.prompts import (  # noqa: E402
    build_topocanvas_round0_prompt,
    build_topocanvas_round1_prompt,
)
from topozoom.rshr_loader import PyArrowRSHRDataset  # noqa: E402
from topozoom.topocanvas import TopoCanvasSession, parse_zoom_action  # noqa: E402


def _make_synthetic_uhr_scene(width: int = 4096, height: int = 4096, seed: int = 20261227) -> Image.Image:
    """Synthesize a 16-MP UHR remote-sensing-like image with embedded meter-scale targets."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(55, 105, size=(height, width, 3), dtype=np.uint8)

    # Embedded high-frequency target cluster in [400..500, 400..500]
    y0, y1 = int(0.40 * height), int(0.50 * height)
    x0, x1 = int(0.40 * width), int(0.50 * width)
    patch = arr[y0:y1, x0:x1]
    patch[:, ::4, :] = 248
    patch[:, 2::4, :] = 14

    # Second distant landmark in [720..820, 180..280]
    ly0, ly1 = int(0.18 * height), int(0.28 * height)
    lx0, lx1 = int(0.72 * width), int(0.82 * width)
    arr[ly0:ly1, lx0:lx1, 0] = 220
    arr[ly0:ly1, lx0:lx1, 1] = 60
    arr[ly0:ly1, lx0:lx1, 2] = 40
    return Image.fromarray(arr, mode="RGB")


def _high_freq_energy(img: Image.Image) -> float:
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    dx = np.abs(np.diff(gray, axis=1)).mean()
    dy = np.abs(np.diff(gray, axis=0)).mean()
    return float(dx + dy)


def run_synthetic_smoke(seed: int = 20261227) -> Dict[str, Any]:
    """Run all end-to-end synthetic checks and return a structured diagnostics dictionary."""
    # 1. TopoCanvas grid, multi-region zoom, scan_grid, and counterfactual blur
    img_uhr = _make_synthetic_uhr_scene(4096, 4096, seed=seed)
    sess = TopoCanvasSession(img_uhr, global_max_side=980, crop_max_side=560, crop_min_side=336, draw_grid=True)
    assert sess.global_canvases[0].size == (980, 980)

    sample_doc = {
        "question": "Compare the high-frequency structure near the center with the red landmark in the northeast.",
        "multi-choice options": ["(A) Urban", "(B) Industrial", "(C) Water", "(D) Forest"],
        "category": TASK_PAIRS[12],
    }
    round0_prompt = build_topocanvas_round0_prompt(sample_doc, sess.orig_sizes, allow_direct_answer=True)
    assert "zoom_multi" in round0_prompt

    model_tool_out = '<tool_call>{"action": "zoom_multi", "boxes": [[400, 400, 500, 500], [720, 180, 820, 280]]}</tool_call>'
    act, status = parse_zoom_action(model_tool_out, question_has_pixel_coords=False)
    assert status == "valid" and act is not None and len(act.boxes) == 2

    obs = sess.execute_action(act, include_minimap=True, allow_multi=True)
    assert len(obs.records) == 2 and obs.minimap is not None
    round1_prompt = build_topocanvas_round1_prompt(sample_doc, obs.summary_text, allow_deep_zoom=False)
    assert "TopoCanvas" in round1_prompt

    blur0 = sess.render_counterfactual_blur(obs.records[0])
    assert blur0.size == obs.records[0].image.size
    hf_highres = _high_freq_energy(obs.records[0].image)
    hf_blur = _high_freq_energy(blur0)
    assert hf_highres > hf_blur * 1.5, f"Expected high-res HF ({hf_highres}) >> blur ({hf_blur})"

    grid_obs = sess.scan_grid(quadrant="full", rows=2, cols=2, overlap=0.05)
    assert len(grid_obs.records) == 4

    px_obs = sess.zoom_pixel_boxes([[1640, 1640, 1740, 1740]], dual_scale_context=True)
    assert len(px_obs.records) == 2

    # 2. Counterfactual Evidence Gain (Delta_CEG) and CEG-GRPO reward ordering
    delta_ceg_pos = compute_delta_ceg_from_logprobs(-0.15, -1.45)
    delta_ceg_neg = compute_delta_ceg_from_logprobs(-0.80, -0.75)
    cfg = CEGRewardConfig(alpha_fmt=0.15, alpha_evid=0.35, delta_margin=0.05, tau_scale=0.50, lambda_cost=0.02)
    rew_genuine = compute_ceg_grpo_reward(1.0, 1.0, delta_ceg=delta_ceg_pos, k_tokens_cost=1.35, cfg=cfg)
    rew_direct = compute_ceg_grpo_reward(1.0, 1.0, delta_ceg=0.0, k_tokens_cost=0.0, cfg=cfg)
    rew_lucky = compute_ceg_grpo_reward(1.0, 1.0, delta_ceg=delta_ceg_neg, k_tokens_cost=1.35, cfg=cfg)
    assert rew_genuine["total_reward"] > rew_direct["total_reward"] > rew_lucky["total_reward"]
    ceg_diag = summarize_ceg_diagnostics([delta_ceg_neg, 0.02, 0.45, delta_ceg_pos], [0.45, 0.50, 0.72, 0.86], [0.47, 0.49, 0.45, 0.23])
    assert ceg_diag["n"] == 4 and ceg_diag["mean_prob_gain_pp"] > 0.0

    # 3. Upfront option probability readout, Exact Clopper-Pearson SGR, and Marginal CRC
    probs_sharp = choice_distribution_from_logprobs({"\u0120B": -0.04, "A": -4.2, "C": -5.0, "D": -5.5})
    probs_uncertain = choice_distribution_from_logprobs({"A": -1.35, "B": -1.38, "C": -1.41, "D": -1.42})
    h_sharp = predictive_entropy(probs_sharp)
    h_uncertain = predictive_entropy(probs_uncertain)
    assert h_sharp < 0.15 and h_uncertain > 1.35

    rng = np.random.default_rng(seed)
    n_cal = 625
    cal_confs = np.concatenate([rng.uniform(0.94, 0.999, size=275), rng.uniform(0.28, 0.88, size=n_cal - 275)])
    cal_probs_true = np.where(cal_confs >= 0.94, 0.95, 0.58)
    cal_correct = (rng.random(n_cal) < cal_probs_true).astype(int)

    sgr_cal = calibrate_sgr_abstention(cal_confs, cal_correct, alpha_target=0.15, delta=0.05, n_grid=25)
    crc_cal = calibrate_marginal_crc_abstention(cal_confs, cal_correct, alpha_target=0.05)
    assert sgr_cal.n_cal == n_cal and sgr_cal.val_coverage > 25.0 and sgr_cal.val_selective_acc >= 85.0
    assert crc_cal.n_cal == n_cal and crc_cal.val_coverage > 25.0 and crc_cal.ucb_risk_pct <= 5.0

    # Transfer frozen calibration thresholds to a synthetic shifted test set
    n_test = 1000
    test_confs = np.concatenate([rng.uniform(0.94, 0.999, size=340), rng.uniform(0.25, 0.88, size=n_test - 340)])
    test_probs_true = np.where(test_confs >= 0.94, 0.92, 0.50)
    test_correct = (rng.random(n_test) < test_probs_true).astype(int)
    accepted_sgr = test_confs >= sgr_cal.threshold_score
    oos_sgr_cov = 100.0 * float(accepted_sgr.mean())
    oos_sgr_risk = 100.0 * float(1.0 - test_correct[accepted_sgr].mean()) if accepted_sgr.any() else 0.0
    assert oos_sgr_cov > 20.0 and oos_sgr_risk <= 15.0

    rc_curve = risk_coverage_curve(test_confs, test_correct, coverages=(1.0, 0.7, 0.4))
    assert rc_curve[-1]["selective_acc_pct"] > rc_curve[0]["selective_acc_pct"]

    # Multi-view jitter and weighted aggregation
    j_boxes = jitter_boxes_for_view(act.boxes, view_idx=1)
    assert len(j_boxes) == 2
    best_ch, agg_probs, agree = aggregate_ceg_weighted_votes(
        [probs_uncertain, probs_sharp, probs_sharp],
        view_weights=[1.5 - h_uncertain, 1.5 - h_sharp, 1.5 - h_sharp],
    )
    assert best_ch == "B" and agg_probs["B"] > 0.75 and math.isclose(agree, 2.0 / 3.0)

    # 4. Official XLRS protocol extraction + PyArrow RSHR zero-cache loader round-trip
    extracted = extract_answer_from_response("Inspection confirms industrial buildings. <answer>B</answer>")
    assert extracted == "B" and score_prediction(extracted, "B") == 1
    agg_xlrs = aggregate_xlrs_results(
        [
            {"category": TASK_PAIRS[0], "pred_answer": "A", "gt_answer": "A"},
            {"category": TASK_PAIRS[1], "pred_answer": "C", "gt_answer": "C"},
        ]
    )
    assert agg_xlrs["macro_avg"] == 100.0

    with tempfile.TemporaryDirectory(prefix="topozoom_smoke_") as tmpdir:
        data_dir = Path(tmpdir) / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (30, 90, 150)).save(buf, format="PNG")
        tbl = pa.table(
            {
                "id": [0],
                "turn_id": [0],
                "category": ["color"],
                "question": ["What color is the synthetic roof?"],
                "answer": ["A"],
                "options": [json.dumps({"A": "Blue", "B": "Red", "C": "Green", "D": "White"})],
                "image_1_path": ["synthetic_0.png"],
                "image_1": [{"bytes": buf.getvalue(), "path": "synthetic_0.png"}],
                "image_2": [None],
                "image_3": [None],
            }
        )
        pq.write_table(tbl, data_dir / "test-00000-of-00001.parquet")
        ds = PyArrowRSHRDataset(tmpdir, max_cached_shards=1)
        assert len(ds) == 1 and ds[0]["image_1"].size == (64, 64)

    return {
        "status": "PASS",
        "seed": seed,
        "topocanvas": {
            "global_size": list(sess.global_canvases[0].size),
            "multi_region_crops": len(obs.records),
            "scan_grid_tiles": len(grid_obs.records),
            "hf_energy_highres": round(hf_highres, 3),
            "hf_energy_blur": round(hf_blur, 3),
            "hf_ratio": round(hf_highres / max(1e-6, hf_blur), 2),
        },
        "ceg_grpo": {
            "delta_ceg_pos": round(delta_ceg_pos, 4),
            "reward_genuine": round(rew_genuine["total_reward"], 4),
            "reward_direct": round(rew_direct["total_reward"], 4),
            "reward_lucky": round(rew_lucky["total_reward"], 4),
        },
        "selective_risk": {
            "entropy_sharp": round(h_sharp, 4),
            "entropy_uncertain": round(h_uncertain, 4),
            "sgr_threshold": sgr_cal.threshold_score,
            "sgr_cal_cov_pct": sgr_cal.val_coverage,
            "sgr_oos_cov_pct": round(oos_sgr_cov, 2),
            "sgr_oos_risk_pct": round(oos_sgr_risk, 2),
            "crc_threshold": crc_cal.threshold_score,
            "crc_cal_cov_pct": crc_cal.val_coverage,
            "crc_ucb_risk_pct": crc_cal.ucb_risk_pct,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end synthetic smoke test for TopoZoom-R1.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        default=True,
        help="Run fully self-contained zero-data, zero-GPU synthetic verification",
    )
    parser.add_argument("--seed", type=int, default=20261227)
    args = parser.parse_args()
    report = run_synthetic_smoke(seed=args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
