"""Zero-GPU unit tests for helper functions in training, evaluation, and dataset scripts."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

import pytest
from PIL import Image

from topozoom.topocanvas import TopoCanvasSession, ZoomAction, parse_zoom_action

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_selective_risk_runner_helpers() -> None:
    mod = _load_script("scripts/eval_selective_risk.py", "eval_selective_risk")
    assert mod.infer_valid_choices("Q?", ["(A) x", "(B) y", "(C) z", "(D) w"]) == ("A", "B", "C", "D")
    assert mod.infer_valid_choices("Q?\n(A) x\n(B) y\n(C) z\n(D) w\n(E) u") == ("A", "B", "C", "D", "E")

    esc1 = mod.build_jittered_action(None, [(4000, 4000)], view_idx=1)
    assert esc1.primitive == "scan_grid" and esc1.rows == 2 and esc1.cols == 2

    base_px = ZoomAction(
        primitive="zoom_multi",
        pixel_boxes=[(10, 10, 110, 110), (3900, 3900, 3995, 3995)],
        image_indices=[0, 0],
    )
    j1 = mod.build_jittered_action(base_px, [(4000, 4000)], view_idx=1)
    assert len(j1.pixel_boxes) == 2
    for x1, y1, x2, y2 in j1.pixel_boxes:
        assert 0 <= x1 < x2 <= 4000 and 0 <= y1 < y2 <= 4000

    v_probs = [
        {"A": 0.40, "B": 0.35, "C": 0.15, "D": 0.10},
        {"A": 0.03, "B": 0.92, "C": 0.03, "D": 0.02},
        {"A": 0.05, "B": 0.88, "C": 0.04, "D": 0.03},
        {"A": 0.04, "B": 0.90, "C": 0.03, "D": 0.03},
    ]
    pred, conf, agree = mod.aggregate_multiview_predictions(
        v_probs, ["A", "B", "B", "B"], ("A", "B", "C", "D"), is_multi_option=False
    )
    assert pred == "B" and conf > 0.75 and abs(agree - 0.75) < 1e-6

    mpred, _, _ = mod.aggregate_multiview_predictions(
        v_probs, ["AB", "BC", "BC", "BC"], ("A", "B", "C", "D"), is_multi_option=True
    )
    assert mpred == "BC"

    assert mod.should_trigger_multiview(0.85, 0.62, has_pixel_boxes=False, lock_pixel_boxes=True) is True
    assert mod.should_trigger_multiview(0.40, 0.62, has_pixel_boxes=False, lock_pixel_boxes=True) is False
    assert mod.should_trigger_multiview(0.85, 0.62, has_pixel_boxes=True, lock_pixel_boxes=True) is False
    assert mod.should_trigger_multiview(0.85, 0.62, has_pixel_boxes=True, lock_pixel_boxes=False) is True


def test_rshr_multiturn_dialog_grouping_and_mtem_scoring() -> None:
    mod = _load_script("scripts/eval_multiturn_rshr.py", "eval_multiturn_rshr")
    fake_meta = [
        {"ds_idx": 10, "sample_id": "rshr_1620_2", "category": "multitrun-future_prediction"},
        {"ds_idx": 8, "sample_id": "rshr_1620_0", "category": "multitrun-future_prediction"},
        {"ds_idx": 9, "sample_id": "rshr_1620_1", "category": "multitrun-future_prediction"},
        {"ds_idx": 11, "sample_id": "rshr_99_0", "category": "color"},
        {"ds_idx": 20, "sample_id": "rshr_1621_0", "category": "multturn_anomaly_detection"},
        {"ds_idx": 21, "sample_id": "rshr_1621_1", "category": "multturn_anomaly_detection"},
    ]
    dialogs = mod.group_rshr_multiturn_dialogs(fake_meta)
    assert len(dialogs) == 2
    assert [m["sample_id"] for m in dialogs[0]] == ["rshr_1620_0", "rshr_1620_1", "rshr_1620_2"]

    turn_recs = [
        {"dialog_id": "rshr_1620", "category": "multitrun-future_prediction", "correct": 1},
        {"dialog_id": "rshr_1620", "category": "multitrun-future_prediction", "correct": 1},
        {"dialog_id": "rshr_1620", "category": "multitrun-future_prediction", "correct": 1},
        {"dialog_id": "rshr_1621", "category": "multturn_anomaly_detection", "correct": 1},
        {"dialog_id": "rshr_1621", "category": "multturn_anomaly_detection", "correct": 0},
    ]
    summary = mod.compute_strict_mtem_summary(turn_recs)
    assert summary["n_dialogs"] == 2
    assert summary["exact_dialogs"] == 1
    assert summary["mtem_at_1_pct"] == 50.0
    assert summary["mt3_macro_turn_acc_pct"] == 75.0


def test_balanced_sft_builder_helpers() -> None:
    mod = _load_script("scripts/build_balanced_sft.py", "build_balanced_sft")
    raw = (
        "<image>\nSelect all land use types depicted. The choices are listed below:\n"
        "(A) Barn\n(B) Farmland\n(C) Parking Lot\n(D) Forest\n"
        "Select the best answer(s) for the multiple-choice question based on the image."
    )
    stem, opts = mod.split_geo_question_and_options(raw)
    assert stem == "Select all land use types depicted."
    assert opts == ["(A) Barn", "(B) Farmland", "(C) Parking Lot", "(D) Forest"]

    rng = random.Random(42)
    seen_gts = set()
    for _ in range(10):
        new_opts, new_gt = mod.permute_mcq_options(opts, "BC", rng)
        opt_map = {o[1]: o[4:] for o in new_opts}
        assert {opt_map[ch] for ch in new_gt} == {"Farmland", "Parking Lot"}
        seen_gts.add(new_gt)
    assert len(seen_gts) >= 3


def test_ceg_grpo_rl_math_and_counterfactual_blur_parity() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    mod = _load_script("scripts/train_ceg_grpo.py", "train_ceg_grpo")

    assert mod._check_format_reward("<answer>A</answer>", zoomed=False, tool_status="no_tool", pred_answer="A", had_tool_attempt=False) == 1.0
    assert mod._check_format_reward("<tool_call>{bad}</tool_call><answer>A</answer>", zoomed=False, tool_status="parse_error", pred_answer="A", had_tool_attempt=True) == 0.0

    ref_lps = torch.tensor([-0.5, -1.0, -0.2], dtype=torch.float32)
    cur_same = ref_lps.clone().requires_grad_(True)
    _, _, kl0 = mod._compute_k3_kl_and_pg_loss(cur_same, ref_lps, adv=0.0, const_norm_len=128.0, kl_beta=0.10)
    assert abs(kl0) < 1e-6

    cur_hi = (ref_lps + 0.4).detach().requires_grad_(True)
    loss_hi, _, kl_hi = mod._compute_k3_kl_and_pg_loss(cur_hi, ref_lps, adv=0.0, const_norm_len=128.0, kl_beta=0.5)
    assert kl_hi > 0.0
    loss_hi.backward()
    assert torch.all(cur_hi.grad > 0)

    im = Image.new("RGB", (2400, 1800), (60, 120, 90))
    sess = TopoCanvasSession([im], global_max_side=980, crop_max_side=560, draw_grid=True)
    act, st = parse_zoom_action('<tool_call>{"action": "zoom_multi", "boxes": [[100, 100, 350, 350], [600, 600, 850, 850]]}</tool_call>')
    assert st == "valid" and act is not None
    obs = sess.execute_action(act, include_minimap=True, allow_multi=True)
    hi_imgs = obs.images(include_minimap=True)
    blur_imgs = mod._build_counterfactual_blur_images(sess, obs, include_minimap=True, max_count=len(hi_imgs))
    assert len(hi_imgs) == len(blur_imgs) == 3
    for hi, bl in zip(hi_imgs, blur_imgs):
        assert bl.size == hi.size
