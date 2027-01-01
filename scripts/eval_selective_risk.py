#!/usr/bin/env python3
"""Upfront confidence readout, exact SGR / Marginal CRC calibration, and multi-view evaluation.

Supports three evaluation modes under a unified zero-leakage protocol:
  1. --dataset calibration:
       Fits predictive-entropy quantiles (q50..q85), exact Clopper-Pearson + Bonferroni
       Selective Guaranteed Risk (SGR) thresholds, and exact Marginal Conformal Risk
       Control (CRC) thresholds strictly on a disjoint calibration split. Writes
       `selective_risk_thresholds.json`.
  2. --dataset xlrs (XLRS-Bench-lite, 3,080 queries across 13 L-3 subtasks)
  3. --dataset rshr (RSHR-Bench, 1,932 queries across 17 categories)

Default operating point (`--num-views 1`):
  - One-round adaptive TopoCanvas inference (direct overview answer vs multi-region zoom).
  - Prefix-cached 1-token upfront option readout (`<answer>` choice distribution and
    Shannon entropy H_vis) before full CoT decoding for low-overhead deferral (~53.6 ms).
Optional shifted multi-view audit (`--num-views 4`):
  - Triggers spatially shifted re-cropping on high-entropy queries (H_vis >= tau_H)
    with coordinate locking on explicit pixel-box queries.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from datasets import load_from_disk
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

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
from topozoom.eval_protocol import (  # noqa: E402
    SUBTASK_SHORT_NAMES,
    aggregate_xlrs_results,
    extract_answer_from_response,
    is_multi_option_task,
    normalize_gt_answer,
    score_prediction,
)
from topozoom.prompts import (  # noqa: E402
    build_topocanvas_round0_prompt,
    build_topocanvas_round1_prompt,
    question_mentions_pixel_box,
)
from topozoom.rshr_loader import PyArrowRSHRDataset  # noqa: E402
from topozoom.topocanvas import (  # noqa: E402
    TopoCanvasSession,
    ZoomAction,
    ensure_rgb,
    parse_zoom_action,
)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _make_user_msg(num_images: int, text: str) -> Dict[str, Any]:
    return {"role": "user", "content": [{"type": "image"} for _ in range(num_images)] + [{"type": "text", "text": text}]}


def infer_valid_choices(question: str, options: Optional[Sequence[str]] = None) -> Tuple[str, ...]:
    """Infer valid MCQ option letters (e.g., ('A','B','C','D') or ('A','B','C','D','E'))."""
    found: List[str] = []
    if options:
        for opt in options:
            m = re.match(r"^\s*\(?([A-F])\)?[\.\):]?\s+", str(opt).strip())
            if m and m.group(1) not in found:
                found.append(m.group(1))
    if not found:
        for m in re.finditer(r"(?:^|\n)\s*\(?([A-F])\)?[\.\)]\s+", question):
            ch = m.group(1)
            if ch not in found:
                found.append(ch)
    if len(found) >= 2:
        return tuple(sorted(found))
    return ("A", "B", "C", "D")


def jitter_pixel_box(
    pbox: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    view_idx: int,
) -> Tuple[int, int, int, int]:
    """Deterministic scale and directional shift jitter for explicit pixel bounding boxes."""
    if view_idx == 0:
        return pbox
    schedule = [
        (1.00, 0.00, 0.00),
        (1.30, 0.00, 0.00),
        (1.18, -0.10, -0.10),
        (1.18, +0.10, +0.10),
        (1.18, +0.10, -0.10),
        (1.18, -0.10, +0.10),
        (1.50, 0.00, 0.00),
        (0.85, 0.00, 0.00),
    ]
    sf, dx_f, dy_f = schedule[view_idx % len(schedule)]
    x1, y1, x2, y2 = pbox
    w = max(16.0, float(x2 - x1))
    h = max(16.0, float(y2 - y1))
    cx = 0.5 * (x1 + x2) + dx_f * w
    cy = 0.5 * (y1 + y2) + dy_f * h
    nw = w * sf
    nh = h * sf
    nx1 = max(0, min(img_w - 2, int(round(cx - 0.5 * nw))))
    ny1 = max(0, min(img_h - 2, int(round(cy - 0.5 * nh))))
    nx2 = max(nx1 + 1, min(img_w, int(round(cx + 0.5 * nw))))
    ny2 = max(ny1 + 1, min(img_h, int(round(cy + 0.5 * nh))))
    return (nx1, ny1, nx2, ny2)


def build_jittered_action(
    base_action: Optional[ZoomAction],
    orig_sizes: Sequence[Tuple[int, int]],
    view_idx: int,
) -> ZoomAction:
    """Create a deterministic shifted view TopoCanvas action for multi-view auditing."""
    if base_action is None:
        if view_idx % 3 == 1:
            return ZoomAction(primitive="scan_grid", rows=2, cols=2, image_indices=[0])
        if view_idx % 3 == 2:
            return ZoomAction(
                primitive="zoom_multi",
                boxes=[(200, 200, 800, 800), (50, 50, 950, 550)],
                image_indices=[0, 0],
            )
        return ZoomAction(
            primitive="zoom_multi",
            boxes=[(50, 450, 950, 950), (250, 250, 750, 750)],
            image_indices=[0, 0],
        )

    if base_action.pixel_boxes:
        j_pboxes: List[Tuple[int, int, int, int]] = []
        idxs = base_action.image_indices or [0] * len(base_action.pixel_boxes)
        for bi, pb in enumerate(base_action.pixel_boxes):
            im_i = idxs[bi] if bi < len(idxs) else 0
            im_i = max(0, min(len(orig_sizes) - 1, im_i))
            w, h = orig_sizes[im_i]
            j_pboxes.append(jitter_pixel_box(pb, w, h, view_idx))
        return ZoomAction(
            primitive=base_action.primitive,
            pixel_boxes=j_pboxes,
            image_indices=list(idxs),
            with_context=base_action.with_context,
        )

    if base_action.primitive == "scan_grid":
        alt_boxes = [
            [(150, 150, 850, 850), (0, 0, 600, 600)],
            [(400, 0, 1000, 600), (0, 400, 600, 1000)],
            [(400, 400, 1000, 1000), (200, 200, 800, 800)],
        ]
        chosen = alt_boxes[(view_idx - 1) % len(alt_boxes)]
        img_i = base_action.image_indices[0] if base_action.image_indices else 0
        return ZoomAction(primitive="zoom_multi", boxes=chosen, image_indices=[img_i, img_i])

    if base_action.boxes:
        j_boxes = jitter_boxes_for_view(base_action.boxes, view_idx)
        return ZoomAction(
            primitive=base_action.primitive,
            boxes=j_boxes,
            image_indices=list(base_action.image_indices),
            with_context=base_action.with_context,
        )

    return ZoomAction(primitive="scan_grid", rows=2, cols=2, image_indices=[0])


PRE_COT_ENTROPY_PREFIX = "Based on the visual evidence, the final answer letter is <answer>"


def should_trigger_multiview(
    entropy_pass1: float,
    tau_h: float,
    has_pixel_boxes: bool,
    lock_pixel_boxes: bool = True,
) -> bool:
    """Coordinate-locked entropy gating rule for optional shifted multi-view re-cropping."""
    if lock_pixel_boxes and has_pixel_boxes:
        return False
    return float(entropy_pass1) >= float(tau_h)


def aggregate_multiview_predictions(
    view_probs: Sequence[Mapping[str, float]],
    view_preds: Sequence[str],
    choices: Sequence[str],
    is_multi_option: bool,
) -> Tuple[str, float, float]:
    """Aggregate M views via sharpness-weighted fusion of predictions and option probabilities."""
    assert len(view_probs) == len(view_preds) and len(view_probs) > 0
    entropies = [predictive_entropy(vp) for vp in view_probs]
    sharp_weights = [1.5 - h for h in entropies]

    if not is_multi_option:
        fused_views: List[Dict[str, float]] = []
        for vp, pred in zip(view_probs, view_preds):
            p_clean = str(pred or "").strip().upper()
            if len(p_clean) == 1 and p_clean in choices:
                fused = {
                    ch: 0.65 * (1.0 if ch == p_clean else 0.0) + 0.35 * float(vp.get(ch, 0.0))
                    for ch in choices
                }
            else:
                fused = {ch: float(vp.get(ch, 0.0)) for ch in choices}
            fused_views.append(fused)
        best_ch, agg_probs, agree = aggregate_ceg_weighted_votes(
            fused_views, view_weights=sharp_weights, choices=choices
        )
        return best_ch, float(agg_probs.get(best_ch, 0.0)), float(agree)

    ws = [max(0.1, math.exp(min(3.0, max(-2.0, w)))) for w in sharp_weights]
    w_sum = sum(ws)
    norm_w = [w / w_sum for w in ws]

    letter_score: Dict[str, float] = defaultdict(float)
    for pred, nw in zip(view_preds, norm_w):
        for ch in set(pred.upper()):
            if ch in choices:
                letter_score[ch] += nw

    selected = sorted(ch for ch, sc in letter_score.items() if sc >= 0.5)
    if not selected:
        best_idx = min(range(len(entropies)), key=lambda i: entropies[i])
        final_pred = view_preds[best_idx]
    else:
        final_pred = "".join(selected)

    best_idx = min(range(len(entropies)), key=lambda i: entropies[i])
    conf = max(view_probs[best_idx].values()) if view_probs[best_idx] else 0.0
    agree = sum(1 for pr in view_preds if pr == final_pred) / float(len(view_preds))
    return final_pred, float(conf), float(agree)


class SelectiveRiskVLLMRunner:
    """vLLM runner supporting one-round zooming generation and 1-token choice logprobs."""

    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int = 1,
        max_model_len: int = 16384,
        gpu_memory_utilization: float = 0.88,
        limit_images: int = 10,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 1605632,
    ) -> None:
        from transformers import AutoProcessor
        from vllm import LLM

        self.processor = AutoProcessor.from_pretrained(model_path, min_pixels=min_pixels, max_pixels=max_pixels)
        llm_kwargs: Dict[str, Any] = {
            "model": model_path,
            "tensor_parallel_size": tensor_parallel_size,
            "dtype": "bfloat16",
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "limit_mm_per_prompt": {"image": limit_images},
            "mm_processor_kwargs": {"min_pixels": min_pixels, "max_pixels": max_pixels},
            "enable_prefix_caching": True,
            "disable_custom_all_reduce": True,
            "trust_remote_code": True,
        }
        try:
            self.llm = LLM(**llm_kwargs)
        except TypeError:
            llm_kwargs.pop("mm_processor_kwargs", None)
            self.llm = LLM(**llm_kwargs)

    def _fmt(self, messages: List[Dict[str, Any]], append_prefix: str = "") -> str:
        s = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return s + append_prefix

    def generate_batch(
        self,
        requests: List[Tuple[List[Dict[str, Any]], List[Image.Image]]],
        max_new_tokens: int = 256,
    ) -> List[Dict[str, Any]]:
        from vllm import SamplingParams

        if not requests:
            return []
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_new_tokens)
        inputs = [
            {
                "prompt": self._fmt(msgs),
                "multi_modal_data": {"image": imgs if len(imgs) > 1 else imgs[0]},
            }
            for msgs, imgs in requests
        ]
        outs = self.llm.generate(inputs, sampling_params=sp, use_tqdm=False)
        return [
            {
                "text": o.outputs[0].text,
                "prompt_tokens": len(o.prompt_token_ids),
                "completion_tokens": len(o.outputs[0].token_ids),
            }
            for o in outs
        ]

    def probe_choice_logprobs_batch(
        self,
        requests: List[Tuple[Any, ...]],
    ) -> List[Tuple[Dict[str, float], float]]:
        """1-token forced `<answer>` prefix readout returning (choice_probs, entropy)."""
        from vllm import SamplingParams

        if not requests:
            return []
        sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=1, logprobs=20)
        inputs = []
        choices_list = []
        for req in requests:
            if len(req) == 4:
                msgs, imgs, choices, prefix = req
            else:
                msgs, imgs, choices = req
                prefix = "<answer>"
            inputs.append(
                {
                    "prompt": self._fmt(msgs, append_prefix=prefix),
                    "multi_modal_data": {"image": imgs if len(imgs) > 1 else imgs[0]},
                }
            )
            choices_list.append(choices)
        outs = self.llm.generate(inputs, sampling_params=sp, use_tqdm=False)
        results: List[Tuple[Dict[str, float], float]] = []
        for out, choices in zip(outs, choices_list):
            cand = out.outputs[0]
            tok_lps: Dict[str, float] = {}
            if cand.logprobs and len(cand.logprobs) > 0 and cand.logprobs[0]:
                for tid, lp_obj in cand.logprobs[0].items():
                    dec = getattr(lp_obj, "decoded_token", None)
                    if dec is None:
                        dec = self.processor.tokenizer.decode([tid])
                    lp_val = float(getattr(lp_obj, "logprob", lp_obj))
                    tok_lps[str(dec)] = max(tok_lps.get(str(dec), -1e9), lp_val)
            probs = choice_distribution_from_logprobs(tok_lps, choices=choices)
            ent = predictive_entropy(probs)
            results.append((probs, ent))
        return results


def extract_cot_answer_prefix(text: str) -> str:
    """Return CoT prefix up to and including `<answer>` for post-CoT ablation."""
    idx = text.rfind("<answer>")
    if idx != -1:
        return text[:idx] + "<answer>"
    trimmed = text.rstrip()
    return (trimmed + "\n<answer>") if trimmed else "<answer>"


def compute_auroc(scores_pos: Sequence[float], labels_bin: Sequence[int]) -> float:
    """Exact rank-based AUROC for error/correctness separation."""
    pos = [float(s) for s, y in zip(scores_pos, labels_bin) if int(y) == 1]
    neg = [float(s) for s, y in zip(scores_pos, labels_bin) if int(y) == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def compute_ece(probs_c: Sequence[float], labels_bin: Sequence[int], n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error (ECE)."""
    n_all = len(probs_c)
    if n_all == 0:
        return 0.0
    ece_v = 0.0
    for bi in range(n_bins):
        lo, hi = bi / n_bins, (bi + 1) / n_bins
        idxs = [i for i, pr in enumerate(probs_c) if (pr >= lo and (pr < hi or (bi == n_bins - 1 and pr <= hi)))]
        if not idxs:
            continue
        avg_p = sum(float(probs_c[i]) for i in idxs) / len(idxs)
        avg_y = sum(int(labels_bin[i]) for i in idxs) / len(idxs)
        ece_v += (len(idxs) / n_all) * abs(avg_p - avg_y)
    return round(ece_v, 4)


def _load_calibration_rows(jsonl_path: Path) -> List[Dict[str, Any]]:
    rows = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if not ln.strip():
                continue
            r = json.loads(ln)
            q = str(r["question"])
            q_lo = q.lower()
            gt = str(r["gt_answer"]).strip()
            is_mo = (
                ("more than one" in q_lo)
                or ("select the options" in q_lo)
                or ("select all" in q_lo)
                or ("answer(s)" in q_lo)
                or ("types of land use" in q_lo)
            )
            rows.append(
                {
                    "dataset_idx": i,
                    "sample_id": f"cal_{r.get('geo_idx', i)}",
                    "category": str(r.get("bucket", "other")),
                    "short_task": str(r.get("bucket", "other")),
                    "images": list(r["images"]),
                    "question": q,
                    "multi-choice options": [],
                    "is_multi_option": is_mo,
                    "gt_answer": gt,
                }
            )
    return rows


def _format_rshr_options_list(options: Any) -> List[str]:
    if isinstance(options, str):
        try:
            options = json.loads(options)
        except Exception:
            options = [options]
    if isinstance(options, dict):
        return [f"({k}) {v}" for k, v in options.items()]
    if isinstance(options, list):
        return [str(o) for o in options]
    return []


def _load_sample(dataset_name: str, ds: Any, idx: int, global_max_side: int, crop_max_side: int) -> Dict[str, Any]:
    if dataset_name == "calibration":
        m = dict(ds[idx])
        raw_imgs = []
        for img_path in m["images"]:
            with Image.open(img_path) as im:
                im.load()
                raw_imgs.append(ensure_rgb(im).copy())
    elif dataset_name == "rshr":
        im_meta = ds.items_meta[idx]
        raw_imgs = ds.get_images(idx)
        m = {
            "dataset_idx": idx,
            "sample_id": str(im_meta["sample_id"]),
            "category": str(im_meta["category"]),
            "short_task": str(im_meta["category"]),
            "question": str(im_meta["question"]),
            "multi-choice options": _format_rshr_options_list(im_meta["options"]),
            "is_multi_option": bool(im_meta.get("is_multi_option", False)),
            "gt_answer": str(im_meta["gt_answer"]),
        }
    else:
        row = ds[idx]
        raw_imgs = [ensure_rgb(im) for im in row["image"]]
        cat = str(row["category"])
        opts = list(row.get("multi-choice options") or [])
        m = {
            "dataset_idx": idx,
            "sample_id": str(row.get("index", idx)),
            "category": cat,
            "short_task": SUBTASK_SHORT_NAMES.get(cat, cat),
            "question": str(row["question"]),
            "multi-choice options": opts,
            "is_multi_option": is_multi_option_task(cat),
            "gt_answer": normalize_gt_answer(row["answer"]),
        }

    sess = TopoCanvasSession(
        raw_imgs,
        global_max_side=global_max_side,
        crop_max_side=crop_max_side,
        crop_min_side=336,
        draw_grid=True,
        stamp_headers=True,
    )
    m["orig_sizes"] = [list(s) for s in sess.orig_sizes]
    m["choices"] = list(infer_valid_choices(m["question"], m.get("multi-choice options")))
    return {"meta": m, "session": sess}


def main() -> None:
    parser = argparse.ArgumentParser(description="Selective risk control and multi-view evaluation.")
    parser.add_argument("--dataset", choices=["calibration", "xlrs", "rshr"], required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-dir", default=os.environ.get("XLRS_ROOT", "datasets/XLRS-Bench-lite"))
    parser.add_argument("--calibration-jsonl", default="./outputs/splits/calibration_disjoint.jsonl")
    parser.add_argument("--calib-json", default="", help="Path to selective_risk_thresholds.json for OOS eval")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--entropy-quantile", type=float, default=0.75)
    parser.add_argument("--entropy-threshold", type=float, default=-1.0)
    parser.add_argument("--num-views", type=int, default=1, help="1 = default single-round; 4 = shifted multi-view audit")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=24)
    parser.add_argument("--cpu-workers", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--global-max-side", type=int, default=980)
    parser.add_argument("--crop-max-side", type=int, default=560)
    parser.add_argument("--allow-direct-answer", action="store_true", default=True)
    parser.add_argument("--no-lock-pixel-boxes", action="store_true")
    parser.add_argument("--save-all-views", action="store_true")
    parser.add_argument("--post-cot-entropy", action="store_true")
    parser.add_argument("--stratified-per-task", type=int, default=0)
    parser.add_argument("--eval-multiview-on-cal", action="store_true")
    parser.add_argument("--seed", type=int, default=20261227)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_tag = f"_s{args.shard_id}of{args.num_shards}" if args.num_shards > 1 else ""
    out_jsonl = out_dir / f"{args.run_name}{shard_tag}.jsonl"
    out_summary = out_dir / f"{args.run_name}{shard_tag}_summary.json"

    tau_h = float(args.entropy_threshold)
    if (args.dataset != "calibration" or args.eval_multiview_on_cal) and tau_h < 0.0:
        if args.calib_json and Path(args.calib_json).exists():
            calib_data = json.loads(Path(args.calib_json).read_text(encoding="utf-8"))
            q_key = f"q{int(round(args.entropy_quantile * 100))}"
            tau_h = float(calib_data["entropy_thresholds"].get(q_key, calib_data["entropy_thresholds"]["q75"]))
            print(f"[SelectiveRisk] Loaded calibration tau_H ({q_key}) = {tau_h:.4f} from {args.calib_json}", flush=True)
        else:
            tau_h = 0.45
            print(f"[SelectiveRisk] No calib-json provided; using fallback tau_H={tau_h:.4f}", flush=True)

    if args.dataset == "calibration":
        ds: Any = _load_calibration_rows(Path(args.calibration_jsonl))
        total_n = len(ds)
        cats_all = [str(r["category"]) for r in ds]
    elif args.dataset == "rshr":
        ds = PyArrowRSHRDataset(args.data_dir, max_cached_shards=1)
        total_n = len(ds)
        cats_all = [str(m["category"]) for m in ds.items_meta]
    else:
        ds = load_from_disk(args.data_dir)
        if hasattr(ds, "keys") and not isinstance(ds, list):
            split_name = "test" if "test" in ds else ("train" if "train" in ds else next(iter(ds.keys())))
            ds = ds[split_name]
        total_n = len(ds)
        cats_all = [str(c) for c in ds["category"]]

    if args.stratified_per_task > 0:
        rng = random.Random(args.seed)
        by_c: Dict[str, List[int]] = defaultdict(list)
        for idx_c, cat_val in enumerate(cats_all):
            by_c[cat_val].append(idx_c)
        target_idxs: List[int] = []
        for cat_key in sorted(by_c.keys()):
            pool_c = list(by_c[cat_key])
            rng.shuffle(pool_c)
            target_idxs.extend(pool_c[: min(args.stratified_per_task, len(pool_c))])
        target_idxs.sort()
        all_indices = [idx for pos, idx in enumerate(target_idxs) if pos % args.num_shards == args.shard_id]
    else:
        all_indices = [i for i in range(total_n) if i % args.num_shards == args.shard_id]

    done: Dict[int, Dict[str, Any]] = {}
    if out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        rec = json.loads(ln)
                        done[int(rec["dataset_idx"])] = rec
                    except Exception:
                        continue
    pending = [i for i in all_indices if i not in done]
    print(
        f"[SelectiveRisk] dataset={args.dataset} total={len(all_indices)} done={len(done)} "
        f"pending={len(pending)} M={args.num_views}",
        flush=True,
    )

    if pending:
        runner = SelectiveRiskVLLMRunner(
            args.model_path,
            tensor_parallel_size=args.tensor_parallel_size,
            max_model_len=args.max_model_len,
        )
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.cpu_workers) as pool:
            for s in range(0, len(pending), args.chunk_size):
                chunk_idxs = pending[s : s + args.chunk_size]
                prepared = list(
                    pool.map(
                        lambda idx: _load_sample(args.dataset, ds, idx, args.global_max_side, args.crop_max_side),
                        chunk_idxs,
                    )
                )

                r0_reqs = []
                r0_prompts = []
                for item in prepared:
                    m = item["meta"]
                    sess = item["session"]
                    round0_prompt = build_topocanvas_round0_prompt(m, sess.orig_sizes, allow_direct_answer=args.allow_direct_answer)
                    r0_prompts.append(round0_prompt)
                    g_imgs = list(sess.global_canvases)
                    r0_reqs.append(([_make_user_msg(len(g_imgs), round0_prompt)], g_imgs))
                r0_outs = runner.generate_batch(r0_reqs, max_new_tokens=220)

                pass1_state: List[Dict[str, Any]] = []
                r1_reqs = []
                r1_map: List[int] = []
                for idx_in_chunk, (item, round0_prompt, o0) in enumerate(zip(prepared, r0_prompts, r0_outs)):
                    m = item["meta"]
                    sess = item["session"]
                    has_px = question_mentions_pixel_box(m["question"], m.get("multi-choice options"))
                    act, st_str = parse_zoom_action(o0["text"], question_has_pixel_coords=has_px)
                    st: Dict[str, Any] = {
                        "item": item,
                        "round0_prompt": round0_prompt,
                        "o0": o0,
                        "act": act if st_str == "valid" else None,
                        "has_pixel_boxes": bool(has_px or (act is not None and bool(act.pixel_boxes))),
                        "tool_status": st_str,
                        "zoomed": False,
                        "pass1_prompt": round0_prompt,
                        "pass1_imgs": list(sess.global_canvases),
                        "pass1_text": o0["text"],
                        "tok_total": o0["prompt_tokens"] + o0["completion_tokens"],
                    }
                    if act is not None and st_str == "valid":
                        try:
                            want_mm = (not act.pixel_boxes) and (len(act.boxes) >= 2)
                            obs = sess.execute_action(act, include_minimap=want_mm, allow_multi=True)
                            new_imgs = obs.images(include_minimap=want_mm)
                            all_imgs = (list(sess.global_canvases) + new_imgs)[:10]
                            round1_prompt = build_topocanvas_round1_prompt(m, obs.summary_text, allow_deep_zoom=False)
                            st["zoomed"] = True
                            st["pass1_prompt"] = round1_prompt
                            st["pass1_imgs"] = all_imgs
                            r1_reqs.append(([_make_user_msg(len(all_imgs), round1_prompt)], all_imgs))
                            r1_map.append(idx_in_chunk)
                        except Exception:
                            st["act"] = None
                            st["tool_status"] = "exec_error"
                    pass1_state.append(st)

                if r1_reqs:
                    r1_outs = runner.generate_batch(r1_reqs, max_new_tokens=256)
                    for idx_in_chunk, o1 in zip(r1_map, r1_outs):
                        pass1_state[idx_in_chunk]["pass1_text"] = o1["text"]
                        pass1_state[idx_in_chunk]["tok_total"] += o1["prompt_tokens"] + o1["completion_tokens"]

                lp1_reqs = [
                    (
                        [_make_user_msg(len(st["pass1_imgs"]), st["pass1_prompt"])],
                        st["pass1_imgs"],
                        st["item"]["meta"]["choices"],
                        extract_cot_answer_prefix(st["pass1_text"]) if args.post_cot_entropy else PRE_COT_ENTROPY_PREFIX,
                    )
                    for st in pass1_state
                ]
                lp1_outs = runner.probe_choice_logprobs_batch(lp1_reqs)

                for st, (probs1, ent1) in zip(pass1_state, lp1_outs):
                    m = st["item"]["meta"]
                    pred1 = extract_answer_from_response(
                        st["pass1_text"], multi_option=bool(m["is_multi_option"]), official_bare=False
                    )
                    if not pred1 and probs1:
                        pred1 = max(probs1.keys(), key=lambda c: probs1[c])
                    st["probs1"] = probs1
                    st["entropy1"] = ent1
                    st["pred1"] = pred1
                    st["conf1"] = max(probs1.values()) if probs1 else 0.0

                mv_gen_reqs = []
                mv_msgs_imgs_choices: List[Tuple[List[Dict[str, Any]], List[Image.Image], Sequence[str]]] = []
                mv_meta: List[Tuple[int, int]] = []
                if (args.dataset != "calibration" or args.eval_multiview_on_cal) and args.num_views > 1:
                    for idx_in_chunk, st in enumerate(pass1_state):
                        if not should_trigger_multiview(
                            st["entropy1"],
                            tau_h,
                            has_pixel_boxes=bool(st.get("has_pixel_boxes", False)),
                            lock_pixel_boxes=not args.no_lock_pixel_boxes,
                        ):
                            continue
                        m = st["item"]["meta"]
                        sess = st["item"]["session"]
                        for v_idx in range(1, args.num_views):
                            j_act = build_jittered_action(st["act"], sess.orig_sizes, v_idx)
                            try:
                                want_mm = (not j_act.pixel_boxes) and (len(j_act.boxes) >= 2)
                                obs_v = sess.execute_action(j_act, include_minimap=want_mm, allow_multi=True)
                                new_imgs = obs_v.images(include_minimap=want_mm)
                                all_imgs = (list(sess.global_canvases) + new_imgs)[:10]
                                pv = build_topocanvas_round1_prompt(m, obs_v.summary_text, allow_deep_zoom=False)
                                msgs_v = [_make_user_msg(len(all_imgs), pv)]
                                mv_gen_reqs.append((msgs_v, all_imgs))
                                mv_msgs_imgs_choices.append((msgs_v, all_imgs, m["choices"]))
                                mv_meta.append((idx_in_chunk, v_idx))
                            except Exception:
                                continue

                mv_gen_outs = runner.generate_batch(mv_gen_reqs, max_new_tokens=160) if mv_gen_reqs else []
                mv_lp_reqs = [
                    (msgs_v, imgs_v, choices_v, PRE_COT_ENTROPY_PREFIX)
                    for (msgs_v, imgs_v, choices_v) in mv_msgs_imgs_choices
                ]
                mv_lp_outs = runner.probe_choice_logprobs_batch(mv_lp_reqs) if mv_lp_reqs else []

                extra_views: Dict[int, List[Tuple[Dict[str, float], str]]] = defaultdict(list)
                for (idx_in_chunk, _v_idx), o_v, (probs_v, _ent_v) in zip(mv_meta, mv_gen_outs, mv_lp_outs):
                    m = pass1_state[idx_in_chunk]["item"]["meta"]
                    pass1_state[idx_in_chunk]["tok_total"] += o_v["prompt_tokens"] + o_v["completion_tokens"]
                    pred_v = extract_answer_from_response(
                        o_v["text"], multi_option=bool(m["is_multi_option"]), official_bare=False
                    )
                    if not pred_v and probs_v:
                        pred_v = max(probs_v.keys(), key=lambda c: probs_v[c])
                    extra_views[idx_in_chunk].append((probs_v, pred_v))

                with out_jsonl.open("a", encoding="utf-8") as f:
                    for idx_in_chunk, st in enumerate(pass1_state):
                        m = st["item"]["meta"]
                        evs = extra_views.get(idx_in_chunk, [])
                        if evs:
                            v_probs = [st["probs1"]] + [pr for pr, _ in evs]
                            v_preds = [st["pred1"]] + [pred_x for _, pred_x in evs]
                            final_pred, final_conf, agree = aggregate_multiview_predictions(
                                v_probs, v_preds, m["choices"], bool(m["is_multi_option"])
                            )
                            n_views = len(v_probs)
                        else:
                            final_pred = st["pred1"]
                            final_conf = st["conf1"]
                            agree = 1.0
                            n_views = 1

                        rec = {
                            "dataset_idx": m["dataset_idx"],
                            "sample_id": m["sample_id"],
                            "category": m["category"],
                            "short_task": m["short_task"],
                            "gt_answer": m["gt_answer"],
                            "pred_pass1": st["pred1"],
                            "correct_pass1": score_prediction(st["pred1"], m["gt_answer"]),
                            "pred_answer": final_pred,
                            "correct": score_prediction(final_pred, m["gt_answer"]),
                            "entropy_pass1": round(float(st["entropy1"]), 5),
                            "conf_pass1": round(float(st["conf1"]), 5),
                            "conf_final": round(float(final_conf), 5),
                            "agreement": round(float(agree), 4),
                            "num_views": n_views,
                            "zoomed_pass1": st["zoomed"],
                            "has_pixel_boxes": bool(st.get("has_pixel_boxes", False)),
                            "escalated_from_direct": (not st["zoomed"]) and (n_views > 1),
                            "total_tokens": int(st["tok_total"]),
                        }
                        if args.save_all_views:
                            all_vp = [st["probs1"]] + [pr for pr, _ in evs]
                            all_vpr = [st["pred1"]] + [pred_x for _, pred_x in evs]
                            rec["choices"] = list(m["choices"])
                            rec["is_multi_option"] = bool(m["is_multi_option"])
                            rec["view_preds"] = all_vpr
                            rec["view_probs"] = [
                                {k: round(float(v), 5) for k, v in vp.items()} for vp in all_vp
                            ]
                            rec["view_entropies"] = [round(float(predictive_entropy(vp)), 5) for vp in all_vp]
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done[rec["dataset_idx"]] = rec
                    f.flush()
                    os.fsync(f.fileno())

                for item in prepared:
                    item["session"] = None

                done_now = len(done)
                elapsed_m = (time.time() - t0) / 60.0
                if done_now % max(1, args.chunk_size * 4) < args.chunk_size or done_now == len(all_indices):
                    pass1_acc = 100.0 * sum(r["correct_pass1"] for r in done.values()) / max(1, done_now)
                    final_acc = 100.0 * sum(r["correct"] for r in done.values()) / max(1, done_now)
                    avg_v = sum(r["num_views"] for r in done.values()) / max(1, done_now)
                    print(
                        f"[SelectiveRisk] {done_now}/{len(all_indices)} | Pass1={pass1_acc:.2f}% "
                        f"Final={final_acc:.2f}% avg_views={avg_v:.2f} elapsed={elapsed_m:.1f}m",
                        flush=True,
                    )

    recs = list(done.values())
    ents = np.asarray([r["entropy_pass1"] for r in recs], dtype=np.float64)
    confs = [float(r["conf_final"]) for r in recs]
    corrs = [int(r["correct"]) for r in recs]
    pass1_corrs = [int(r["correct_pass1"]) for r in recs]
    pass1_confs = [float(r["conf_pass1"]) for r in recs]
    pass1_neg_ent = [-float(r["entropy_pass1"]) for r in recs]
    pass1_acc = 100.0 * sum(pass1_corrs) / max(1, len(recs))
    final_acc = 100.0 * sum(corrs) / max(1, len(recs))

    summary: Dict[str, Any] = {
        "dataset": args.dataset,
        "model_path": args.model_path,
        "n_samples": len(recs),
        "global_max_side": args.global_max_side,
        "crop_max_side": args.crop_max_side,
        "pass1_micro_acc_pct": round(pass1_acc, 2),
        "final_micro_acc_pct": round(final_acc, 2),
        "gain_pp": round(final_acc - pass1_acc, 2),
        "avg_views": round(sum(r["num_views"] for r in recs) / max(1, len(recs)), 3),
        "triggered_multiview_pct": round(100.0 * sum(1 for r in recs if r["num_views"] > 1) / max(1, len(recs)), 2),
        "escalated_from_direct_pct": round(100.0 * sum(1 for r in recs if r["escalated_from_direct"]) / max(1, len(recs)), 2),
        "pass1_auroc_neg_entropy": compute_auroc(pass1_neg_ent, pass1_corrs),
        "pass1_ece": compute_ece(pass1_confs, pass1_corrs),
        "final_auroc_conf": compute_auroc(confs, corrs),
        "final_ece": compute_ece(confs, corrs),
        "risk_coverage_curve": risk_coverage_curve(confs, corrs),
    }

    if args.dataset != "calibration" and args.calib_json and Path(args.calib_json).exists():
        cal_obj = json.loads(Path(args.calib_json).read_text(encoding="utf-8"))
        oos_eval: Dict[str, Any] = {}
        for ck in ("sgr_alpha_15", "sgr_alpha_10", "marginal_crc_05", "marginal_crc_10"):
            if ck in cal_obj:
                thr = float(cal_obj[ck]["threshold_score"])
                acc_idxs = [i for i, c in enumerate(confs) if float(c) >= thr]
                n_acc = len(acc_idxs)
                n_err = sum(1 - corrs[i] for i in acc_idxs)
                cov = 100.0 * n_acc / max(1, len(recs))
                s_acc = 100.0 * (n_acc - n_err) / max(1, n_acc) if n_acc else 0.0
                marg_risk = 100.0 * n_err / max(1, len(recs))
                oos_eval[ck] = {
                    "alpha_target": cal_obj[ck]["alpha_target"],
                    "method": cal_obj[ck].get("method", ""),
                    "calibration_threshold": round(thr, 5),
                    "n_accepted": n_acc,
                    "test_coverage_pct": round(cov, 2),
                    "test_selective_acc_pct": round(s_acc, 2),
                    "test_selective_risk_pct": round(100.0 - s_acc, 2) if n_acc else 0.0,
                    "test_marginal_risk_pct": round(marg_risk, 2),
                }
        summary["oos_selective_risk"] = oos_eval

    if args.dataset == "xlrs":
        summary["xlrs_pass1"] = aggregate_xlrs_results(
            [{"category": r["category"], "correct": r["correct_pass1"]} for r in recs]
        )
        summary["xlrs_final"] = aggregate_xlrs_results(
            [{"category": r["category"], "correct": r["correct"]} for r in recs]
        )

    if args.dataset == "calibration" and (not args.eval_multiview_on_cal) and (not args.post_cot_entropy):
        thresh_payload = {
            "source_calibration": str(args.calibration_jsonl),
            "model_path": args.model_path,
            "n_cal": len(recs),
            "cal_pass1_acc_pct": round(pass1_acc, 2),
            "entropy_thresholds": {
                "q50": round(float(np.quantile(ents, 0.50)), 5),
                "q60": round(float(np.quantile(ents, 0.60)), 5),
                "q70": round(float(np.quantile(ents, 0.70)), 5),
                "q75": round(float(np.quantile(ents, 0.75)), 5),
                "q80": round(float(np.quantile(ents, 0.80)), 5),
                "q85": round(float(np.quantile(ents, 0.85)), 5),
            },
            "sgr_alpha_15": calibrate_sgr_abstention(confs, corrs, alpha_target=0.15, delta=0.05).__dict__,
            "sgr_alpha_10": calibrate_sgr_abstention(confs, corrs, alpha_target=0.10, delta=0.05).__dict__,
            "marginal_crc_05": calibrate_marginal_crc_abstention(confs, corrs, alpha_target=0.05).__dict__,
            "marginal_crc_10": calibrate_marginal_crc_abstention(confs, corrs, alpha_target=0.10).__dict__,
            "cal_risk_coverage_curve": risk_coverage_curve(confs, corrs),
        }
        _atomic_write_json(out_dir / "selective_risk_thresholds.json", thresh_payload)
        summary["calibration"] = thresh_payload

    _atomic_write_json(out_summary, summary)
    print(f"[SelectiveRisk] DONE -> {out_summary} | Pass1={pass1_acc:.2f}% -> Final={final_acc:.2f}%", flush=True)


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        rc = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
