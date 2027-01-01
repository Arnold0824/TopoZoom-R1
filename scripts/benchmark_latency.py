#!/usr/bin/env python3
"""Isolated Single-GPU End-to-End Latency, Throughput, and Peak VRAM Benchmark.

Profiles zero-contention single-process inference on 1x GPU:
  - Deterministic stratified sample of 104 XLRS-Bench-lite queries (8 per L-3 subtask x 13)
    plus 13 warm-up queries excluded from timing.
  - Times the full end-to-end path (image decode/overview + zoom crop/render + vLLM
    generation + optional upfront option probability readout or shifted multi-view).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from datasets import load_from_disk
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from topozoom.eval_protocol import (  # noqa: E402
    SUBTASK_SHORT_NAMES,
    extract_answer_from_response,
    format_official_bare_prompt,
    is_multi_option_task,
    normalize_gt_answer,
    score_prediction,
)
from topozoom.prompts import (  # noqa: E402
    build_topocanvas_round0_prompt,
    build_topocanvas_round1_prompt,
    question_mentions_pixel_box,
)
from topozoom.topocanvas import TopoCanvasSession, ensure_rgb, parse_zoom_action  # noqa: E402


def _gpu0_mem_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def _stratified_warmup_and_bench(ds: Any, per_task: int, seed: int) -> tuple[List[int], List[int]]:
    """Stratified split: 1 warmup item per subtask (13) + `per_task` timed items per subtask."""
    rng = random.Random(seed)
    by_cat: Dict[str, List[int]] = defaultdict(list)
    for i, cat in enumerate(ds["category"]):
        by_cat[str(cat)].append(i)
    warmup: List[int] = []
    bench: List[int] = []
    for c in sorted(by_cat.keys()):
        pool = list(by_cat[c])
        rng.shuffle(pool)
        warmup.append(pool[0])
        bench.extend(pool[1 : 1 + per_task])
    rng.shuffle(bench)
    return warmup, bench


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated Single-GPU Latency Benchmark on XLRS-Bench-lite.")
    parser.add_argument(
        "--method",
        choices=["bare_7b", "topozoom_m1", "topozoom_m1_precot", "topozoom_shifted_m4"],
        required=True,
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--calib-json", default="./outputs/eval_sgr/selective_risk_thresholds.json")
    parser.add_argument("--data-dir", default=os.environ.get("XLRS_ROOT", "datasets/XLRS-Bench-lite"))
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--per-task", type=int, default=8, help="8 * 13 = 104 timed queries")
    parser.add_argument("--global-max-side", type=int, default=980)
    parser.add_argument("--crop-max-side", type=int, default=560)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.45)
    parser.add_argument("--seed", type=int, default=20261227)
    args = parser.parse_args()

    from eval_selective_risk import (
        PRE_COT_ENTROPY_PREFIX,
        SelectiveRiskVLLMRunner,
        aggregate_multiview_predictions,
        build_jittered_action,
        infer_valid_choices,
        should_trigger_multiview,
    )

    ds_obj = load_from_disk(args.data_dir)
    ds = ds_obj["train"] if hasattr(ds_obj, "keys") and "train" in ds_obj else ds_obj
    warmup_idxs, bench_idxs = _stratified_warmup_and_bench(ds, args.per_task, args.seed)
    assert len(set(warmup_idxs) & set(bench_idxs)) == 0
    assert len(bench_idxs) == args.per_task * 13, f"Expected {args.per_task * 13}, got {len(bench_idxs)}"

    tau_h = 0.70062
    if args.method == "topozoom_shifted_m4" and Path(args.calib_json).exists():
        tau_h = float(json.loads(Path(args.calib_json).read_text(encoding="utf-8"))["entropy_thresholds"]["q75"])

    runner = SelectiveRiskVLLMRunner(
        args.model_path,
        tensor_parallel_size=1,
        max_model_len=16384,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    peak_vram = _gpu0_mem_mib()

    def _run_one(ds_idx: int) -> Dict[str, Any]:
        t_start = time.perf_counter()
        row = ds[ds_idx]
        raw_imgs = [ensure_rgb(im) for im in row["image"]]
        cat = str(row["category"])
        opts = list(row.get("multi-choice options") or [])
        m = {
            "category": cat,
            "short_task": SUBTASK_SHORT_NAMES.get(cat, cat),
            "question": str(row["question"]),
            "multi-choice options": opts,
            "is_multi_option": is_multi_option_task(cat),
            "gt_answer": normalize_gt_answer(row["answer"]),
            "choices": list(infer_valid_choices(str(row["question"]), opts)),
        }
        tok_total = 0
        views_used = 1
        precot_probe_ms = 0.0
        if args.method == "bare_7b":
            scaled = []
            for im in raw_imgs:
                w, h = im.size
                if w * h > 1605632:
                    s = (1605632.0 / (w * h)) ** 0.5
                    im = im.resize((max(28, int(w * s)), max(28, int(h * s))), Image.Resampling.BICUBIC)
                scaled.append(im)
            prompt = format_official_bare_prompt(m)
            msgs = [{"role": "user", "content": [{"type": "image"} for _ in scaled] + [{"type": "text", "text": prompt}]}]
            o = runner.generate_batch([(msgs, scaled)], max_new_tokens=64)[0]
            tok_total = o["prompt_tokens"] + o["completion_tokens"]
            pred = extract_answer_from_response(o["text"], multi_option=m["is_multi_option"], official_bare=True)
        else:
            sess = TopoCanvasSession(
                raw_imgs,
                global_max_side=args.global_max_side,
                crop_max_side=args.crop_max_side,
                crop_min_side=336,
                draw_grid=True,
                stamp_headers=True,
            )
            round0_prompt = build_topocanvas_round0_prompt(m, sess.orig_sizes, allow_direct_answer=True)
            g_imgs = list(sess.global_canvases)
            msgs0 = [{"role": "user", "content": [{"type": "image"} for _ in g_imgs] + [{"type": "text", "text": round0_prompt}]}]
            o0 = runner.generate_batch([(msgs0, g_imgs)], max_new_tokens=220)[0]
            tok_total += o0["prompt_tokens"] + o0["completion_tokens"]
            q_has_px = question_mentions_pixel_box(m["question"], opts)
            act, st_str = parse_zoom_action(o0["text"], question_has_pixel_coords=q_has_px)
            has_px = q_has_px or (act is not None and bool(act.pixel_boxes))

            pass1_prompt, pass1_imgs, pass1_text = round0_prompt, g_imgs, o0["text"]
            if act is not None and st_str == "valid":
                want_mm = (not act.pixel_boxes) and (len(act.boxes) >= 2)
                obs = sess.execute_action(act, include_minimap=want_mm, allow_multi=True)
                pass1_imgs = (g_imgs + obs.images(include_minimap=want_mm))[:10]
                pass1_prompt = build_topocanvas_round1_prompt(m, obs.summary_text, allow_deep_zoom=False)
                msgs1 = [{"role": "user", "content": [{"type": "image"} for _ in pass1_imgs] + [{"type": "text", "text": pass1_prompt}]}]
                o1 = runner.generate_batch([(msgs1, pass1_imgs)], max_new_tokens=256)[0]
                tok_total += o1["prompt_tokens"] + o1["completion_tokens"]
                pass1_text = o1["text"]

            pred = extract_answer_from_response(pass1_text, multi_option=m["is_multi_option"], official_bare=False)
            if args.method == "topozoom_m1_precot":
                t_probe0 = time.perf_counter()
                msgs_probe = [{"role": "user", "content": [{"type": "image"} for _ in pass1_imgs] + [{"type": "text", "text": pass1_prompt}]}]
                runner.probe_choice_logprobs_batch([(msgs_probe, pass1_imgs, m["choices"], PRE_COT_ENTROPY_PREFIX)])
                precot_probe_ms = 1000.0 * (time.perf_counter() - t_probe0)
            elif args.method == "topozoom_shifted_m4":
                t_probe0 = time.perf_counter()
                msgs_probe = [{"role": "user", "content": [{"type": "image"} for _ in pass1_imgs] + [{"type": "text", "text": pass1_prompt}]}]
                probs1, ent1 = runner.probe_choice_logprobs_batch([(msgs_probe, pass1_imgs, m["choices"], PRE_COT_ENTROPY_PREFIX)])[0]
                precot_probe_ms = 1000.0 * (time.perf_counter() - t_probe0)
                if should_trigger_multiview(ent1, tau_h, has_pixel_boxes=has_px, lock_pixel_boxes=True):
                    v_probs = [probs1]
                    v_preds = [pred]
                    mv_reqs, mv_meta = [], []
                    for vi in range(1, 4):
                        j_act = build_jittered_action(act if st_str == "valid" else None, sess.orig_sizes, vi)
                        want_mm = (not j_act.pixel_boxes) and (len(j_act.boxes) >= 2)
                        obs_v = sess.execute_action(j_act, include_minimap=want_mm, allow_multi=True)
                        imgs_v = (g_imgs + obs_v.images(include_minimap=want_mm))[:10]
                        pv = build_topocanvas_round1_prompt(m, obs_v.summary_text, allow_deep_zoom=False)
                        mv_reqs.append(([{"role": "user", "content": [{"type": "image"} for _ in imgs_v] + [{"type": "text", "text": pv}]}], imgs_v))
                        mv_meta.append((mv_reqs[-1][0], imgs_v, m["choices"], PRE_COT_ENTROPY_PREFIX))
                    outs_v = runner.generate_batch(mv_reqs, max_new_tokens=160)
                    lps_v = runner.probe_choice_logprobs_batch(mv_meta)
                    for ov, (pv_prob, _ev) in zip(outs_v, lps_v):
                        tok_total += ov["prompt_tokens"] + ov["completion_tokens"]
                        pr_v = extract_answer_from_response(ov["text"], multi_option=m["is_multi_option"], official_bare=False)
                        v_probs.append(pv_prob)
                        v_preds.append(pr_v)
                    pred, _, _ = aggregate_multiview_predictions(v_probs, v_preds, m["choices"], m["is_multi_option"])
                    views_used = len(v_probs)

        dt = time.perf_counter() - t_start
        return {
            "latency_s": dt,
            "precot_probe_ms": precot_probe_ms,
            "tokens": tok_total,
            "views": views_used,
            "correct": score_prediction(pred, m["gt_answer"]),
        }

    for idx in warmup_idxs:
        _run_one(idx)

    latencies, probe_ms_list, tokens, views, corrs = [], [], [], [], []
    t_wall0 = time.perf_counter()
    for idx in bench_idxs:
        r = _run_one(idx)
        latencies.append(r["latency_s"])
        probe_ms_list.append(r["precot_probe_ms"])
        tokens.append(r["tokens"])
        views.append(r["views"])
        corrs.append(r["correct"])
        peak_vram = max(peak_vram, _gpu0_mem_mib())
    wall_total = time.perf_counter() - t_wall0

    arr = np.asarray(latencies, dtype=np.float64)
    summary = {
        "method": args.method,
        "model_path": args.model_path,
        "n_timed": len(bench_idxs),
        "n_warmup": len(warmup_idxs),
        "global_max_side": args.global_max_side,
        "crop_max_side": args.crop_max_side,
        "gpu_memory_utilization_cap": args.gpu_memory_utilization,
        "bf16_model_weights_gib": 15.57,
        "mean_latency_s": round(float(arr.mean()), 3),
        "median_latency_s": round(float(np.median(arr)), 3),
        "p90_latency_s": round(float(np.quantile(arr, 0.90)), 3),
        "mean_precot_probe_ms": round(float(np.mean(probe_ms_list)), 1),
        "median_precot_probe_ms": round(float(np.median(probe_ms_list)), 1),
        "throughput_qpm": round(60.0 * len(bench_idxs) / max(1e-6, wall_total), 2),
        "avg_tokens": round(float(np.mean(tokens)), 1),
        "avg_views": round(float(np.mean(views)), 3),
        "peak_vram_mib": int(peak_vram),
        "subset_acc_pct": round(100.0 * float(np.mean(corrs)), 2),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[LatencyBench] {args.method} -> {json.dumps(summary)}", flush=True)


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
