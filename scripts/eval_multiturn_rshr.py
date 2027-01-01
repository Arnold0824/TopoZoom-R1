#!/usr/bin/env python3
"""Stateful Multi-Turn Dialog Evaluation (MTEM@1) for RSHR-Bench (114 dialogs, 342 turns).

Evaluates the three official RSHR-Bench multi-turn dialog categories:
  - `multitrun-future_prediction`
  - `multiturn_object_state_judgement`
  - `multturn_anomaly_detection`

Key protocol invariants:
  1. Groups all 342 turns by dialog ID (`rshr_<dialog_id>_<turn>`) ordered by turn index.
  2. Accumulates only model-generated prior answers `(Q_0, pred_0) -> (Q_1, pred_1) -> Q_2`
     with zero ground-truth leakage across turns.
  3. Routes current-turn zoom primitives strictly from the active turn's question text
     so Turn-1 keywords do not bleed into follow-up routing.
  4. Reports per-category turn accuracy, MT-3 macro accuracy, and dialog-level MTEM@1.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from topozoom.eval_protocol import extract_answer_from_response, score_prediction  # noqa: E402
from topozoom.prompts import (  # noqa: E402
    build_topocanvas_round0_prompt,
    build_topocanvas_round1_prompt,
    question_mentions_pixel_box,
)
from topozoom.rshr_loader import PyArrowRSHRDataset, format_rshr_bare_prompt  # noqa: E402
from topozoom.topocanvas import TopoCanvasSession, ensure_rgb, parse_zoom_action  # noqa: E402

RSHR_MT_CATEGORIES = (
    "multitrun-future_prediction",
    "multiturn_object_state_judgement",
    "multturn_anomaly_detection",
)


def parse_dialog_and_turn(sample_id: str) -> Tuple[str, int]:
    """Parse `rshr_<dialog_id>_<turn>` -> `(dialog_id, turn_idx)`."""
    m = re.match(r"^(rshr_.+)_(\d+)$", str(sample_id).strip())
    if m:
        return m.group(1), int(m.group(2))
    return str(sample_id), 0


def group_rshr_multiturn_dialogs(items_meta: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group all RSHR multi-turn metadata entries into ordered per-dialog turn lists."""
    by_dialog: Dict[str, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for m in items_meta:
        if str(m.get("category", "")) not in RSHR_MT_CATEGORIES:
            continue
        dlg_id, turn_i = parse_dialog_and_turn(str(m["sample_id"]))
        by_dialog[dlg_id].append((turn_i, dict(m)))

    dialogs: List[List[Dict[str, Any]]] = []
    for dlg_id in sorted(by_dialog.keys()):
        turns = [item for _, item in sorted(by_dialog[dlg_id], key=lambda x: (x[0], int(x[1]["ds_idx"])))]
        dialogs.append(turns)
    return dialogs


def format_history_context(history: Sequence[Tuple[str, str]]) -> str:
    """Render prior turns `(question, model_answer)` cleanly without leaking ground truth."""
    if not history:
        return ""
    lines = ["Previous conversation context on this same remote sensing scene:"]
    for i, (prev_q, prev_a) in enumerate(history, start=1):
        q_short = " ".join(prev_q.strip().split())
        if len(q_short) > 220:
            q_short = q_short[:217] + "..."
        lines.append(f"- Turn {i} Question: {q_short}")
        lines.append(f"- Turn {i} Your Answer: {prev_a}")
    lines.append("")
    return "\n".join(lines) + "\n"


def compute_strict_mtem_summary(turn_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute per-category turn accuracy, MT-3 macro accuracy, and dialog-level MTEM@1."""
    by_cat: Dict[str, List[int]] = defaultdict(list)
    by_dlg: Dict[str, List[int]] = defaultdict(list)
    by_cat_dlg: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))

    for r in turn_records:
        cat = str(r["category"])
        dlg = str(r["dialog_id"])
        corr = int(r["correct"])
        by_cat[cat].append(corr)
        by_dlg[dlg].append(corr)
        by_cat_dlg[cat][dlg].append(corr)

    cat_acc = {c: round(100.0 * sum(v) / max(1, len(v)), 2) for c, v in sorted(by_cat.items())}
    cat_mtem = {
        c: round(100.0 * sum(1 for tv in dlgs.values() if all(x == 1 for x in tv)) / max(1, len(dlgs)), 2)
        for c, dlgs in sorted(by_cat_dlg.items())
    }
    n_dialogs = len(by_dlg)
    exact_dialogs = sum(1 for tv in by_dlg.values() if all(x == 1 for x in tv))
    mt3_macro = round(sum(cat_acc.values()) / max(1, len(cat_acc)), 2)
    mtem1 = round(100.0 * exact_dialogs / max(1, n_dialogs), 2)
    turn_micro = round(100.0 * sum(int(r["correct"]) for r in turn_records) / max(1, len(turn_records)), 2)
    return {
        "n_dialogs": n_dialogs,
        "n_turns": len(turn_records),
        "exact_dialogs": exact_dialogs,
        "mtem_at_1_pct": mtem1,
        "mt3_macro_turn_acc_pct": mt3_macro,
        "mt_micro_turn_acc_pct": turn_micro,
        "per_category_turn_acc_pct": cat_acc,
        "per_category_mtem_at_1_pct": cat_mtem,
    }


def _downscale_bare(img: Image.Image, max_pixels: int) -> Image.Image:
    img = ensure_rgb(img)
    w, h = img.size
    if w * h <= max_pixels:
        return img
    scale = (max_pixels / float(w * h)) ** 0.5
    nw = max(28, int(round((w * scale) / 28.0)) * 28)
    nh = max(28, int(round((h * scale) / 28.0)) * 28)
    while nw * nh > max_pixels and max(nw, nh) > 28:
        if nw >= nh:
            nw -= 28
        else:
            nh -= 28
    return img.resize((nw, nh), Image.Resampling.BICUBIC)


def _format_opts_list(options: Any) -> List[str]:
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


def _make_user_msg(num_images: int, text: str) -> Dict[str, Any]:
    return {"role": "user", "content": [{"type": "image"} for _ in range(num_images)] + [{"type": "text", "text": text}]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stateful multi-turn MTEM@1 evaluator for RSHR-Bench.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--mode", choices=["bare", "topozoom"], default="topozoom")
    parser.add_argument("--data-dir", default=os.environ.get("RSHR_ROOT", "datasets/RSHR-Bench"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--bare-max-pixels", type=int, default=1605632)
    parser.add_argument("--global-max-side", type=int, default=980)
    parser.add_argument("--crop-max-side", type=int, default=560)
    parser.add_argument("--allow-direct-answer", action="store_true", default=True)
    args = parser.parse_args()

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"{args.run_name}_strict_mt.jsonl"
    out_summary = out_dir / f"{args.run_name}_strict_mt_summary.json"

    ds = PyArrowRSHRDataset(args.data_dir, max_cached_shards=1)
    dialogs = group_rshr_multiturn_dialogs(ds.items_meta)
    print(f"[RSHR-MT] Loaded {len(dialogs)} dialogs ({sum(len(d) for d in dialogs)} turns) | mode={args.mode}", flush=True)

    processor = AutoProcessor.from_pretrained(args.model_path, min_pixels=256 * 28 * 28, max_pixels=args.bare_max_pixels)
    llm_kwargs: Dict[str, Any] = {
        "model": args.model_path,
        "tensor_parallel_size": args.tensor_parallel_size,
        "dtype": "bfloat16",
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": 0.88,
        "limit_mm_per_prompt": {"image": 10},
        "mm_processor_kwargs": {"min_pixels": 256 * 28 * 28, "max_pixels": args.bare_max_pixels},
        "enable_prefix_caching": True,
        "trust_remote_code": True,
    }
    try:
        llm = LLM(**llm_kwargs)
    except TypeError:
        llm_kwargs.pop("mm_processor_kwargs", None)
        llm = LLM(**llm_kwargs)

    def _gen(msgs: List[Dict[str, Any]], imgs: List[Image.Image], max_toks: int) -> Tuple[str, int]:
        prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out = llm.generate(
            [{"prompt": prompt, "multi_modal_data": {"image": imgs if len(imgs) > 1 else imgs[0]}}],
            sampling_params=SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_toks),
            use_tqdm=False,
        )[0]
        return out.outputs[0].text, len(out.prompt_token_ids) + len(out.outputs[0].token_ids)

    t0 = time.time()
    all_records: List[Dict[str, Any]] = []
    if out_jsonl.exists():
        out_jsonl.unlink()

    for d_idx, turns in enumerate(dialogs):
        dlg_id, _ = parse_dialog_and_turn(turns[0]["sample_id"])
        raw_imgs = ds.get_images(int(turns[0]["ds_idx"]))
        bare_imgs = [_downscale_bare(im, args.bare_max_pixels) for im in raw_imgs]
        sess = (
            TopoCanvasSession(raw_imgs, global_max_side=args.global_max_side, crop_max_side=args.crop_max_side, draw_grid=True)
            if args.mode == "topozoom"
            else None
        )
        history: List[Tuple[str, str]] = []

        for t_i, m in enumerate(turns):
            hist_str = format_history_context(history)
            is_mo = bool(m.get("is_multi_option", False))
            zoomed = False
            toks = 0

            if args.mode == "bare":
                prompt = hist_str + format_rshr_bare_prompt(m["question"], m["options"], is_mo)
                txt, toks = _gen([_make_user_msg(len(bare_imgs), prompt)], bare_imgs, max_toks=64)
                pred = extract_answer_from_response(txt, multi_option=is_mo, official_bare=True)
            else:
                assert sess is not None
                opts_list = _format_opts_list(m["options"])
                meta_q = {
                    "question": hist_str + m["question"],
                    "routing_question": m["question"],
                    "multi-choice options": opts_list,
                    "category": m["category"],
                }
                g_imgs = list(sess.global_canvases)
                round0_prompt = build_topocanvas_round0_prompt(meta_q, sess.orig_sizes, allow_direct_answer=args.allow_direct_answer)
                txt0, tk0 = _gen([_make_user_msg(len(g_imgs), round0_prompt)], g_imgs, max_toks=220)
                toks += tk0
                has_px = question_mentions_pixel_box(m["question"], opts_list)
                act, st = parse_zoom_action(txt0, question_has_pixel_coords=has_px)
                if act is not None and st == "valid":
                    try:
                        want_mm = (not act.pixel_boxes) and (len(act.boxes) >= 2)
                        obs = sess.execute_action(act, include_minimap=want_mm, allow_multi=True)
                        all_imgs = (g_imgs + obs.images(include_minimap=want_mm))[:10]
                        round1_prompt = build_topocanvas_round1_prompt(meta_q, obs.summary_text, allow_deep_zoom=False)
                        txt1, tk1 = _gen([_make_user_msg(len(all_imgs), round1_prompt)], all_imgs, max_toks=256)
                        toks += tk1
                        zoomed = True
                        pred = extract_answer_from_response(txt1, multi_option=is_mo, official_bare=False)
                    except Exception:
                        pred = extract_answer_from_response(txt0, multi_option=is_mo, official_bare=False)
                else:
                    pred = extract_answer_from_response(txt0, multi_option=is_mo, official_bare=False)

            corr = score_prediction(pred, m["gt_answer"])
            history.append((m["question"], pred or "unknown"))
            rec = {
                "dialog_id": dlg_id,
                "turn_idx": t_i,
                "ds_idx": int(m["ds_idx"]),
                "sample_id": m["sample_id"],
                "category": m["category"],
                "gt_answer": m["gt_answer"],
                "pred_answer": pred,
                "correct": corr,
                "zoomed": zoomed,
                "tokens": toks,
            }
            all_records.append(rec)
            with out_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if (d_idx + 1) % 20 == 0 or (d_idx + 1) == len(dialogs):
            cur = compute_strict_mtem_summary(all_records)
            print(
                f"[RSHR-MT] {d_idx + 1}/{len(dialogs)} dialogs | MTEM@1={cur['mtem_at_1_pct']:.2f}% "
                f"MT-3={cur['mt3_macro_turn_acc_pct']:.2f}% elapsed={(time.time() - t0) / 60:.1f}m",
                flush=True,
            )

    summary = compute_strict_mtem_summary(all_records)
    summary["model_path"] = args.model_path
    summary["mode"] = args.mode
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[RSHR-MT] DONE -> {out_summary} | MTEM@1={summary['mtem_at_1_pct']:.2f}% MT-3={summary['mt3_macro_turn_acc_pct']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
