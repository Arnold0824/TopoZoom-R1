#!/usr/bin/env python3
"""Paired Counterfactual Visual Evidence Gain (Delta_CEG) Audit.

Given completed TopoCanvas JSONL predictions, selects a paired or stratified subset of
zoomed queries, reconstructs exact lossless high-resolution crops alongside pixel-matched
bilinear thumbnail counterfactual blurs, and measures teacher-forcing log-likelihood gains:
  - Delta_CEG^res   = log p_ref(y* | I_global, I_crop, q) - log p_ref(y* | I_global, I_blur, q)
  - Delta_CEG^total = log p_ref(y* | I_global, I_crop, q) - log p_ref(y* | I_global, q)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from datasets import load_from_disk
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from topozoom.ceg_metric import (  # noqa: E402
    compute_delta_ceg_from_logprobs,
    sequence_target_logprob_from_logits,
    summarize_ceg_diagnostics,
)
from topozoom.eval_protocol import SUBTASK_SHORT_NAMES, format_official_bare_prompt  # noqa: E402
from topozoom.prompts import build_topocanvas_round1_prompt  # noqa: E402
from topozoom.topocanvas import (  # noqa: E402
    CropRecord,
    TopoCanvasSession,
    ensure_rgb,
    norm_box_to_pixels,
    resize_keep_aspect,
    stamp_crop_header,
)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _reconstruct_crop_pairs(
    orig_images: List[Image.Image],
    crops_meta: List[Dict[str, Any]],
    global_max_side: int = 980,
    crop_max_side: int = 560,
    crop_min_side: int = 336,
) -> Tuple[List[Image.Image], List[Image.Image], List[Image.Image]]:
    """Reconstruct global canvases, lossless high-res crops, and pixel-matched blur crops."""
    sess = TopoCanvasSession(
        orig_images,
        global_max_side=global_max_side,
        crop_max_side=crop_max_side,
        crop_min_side=crop_min_side,
        draw_grid=True,
        stamp_headers=True,
    )
    highres_imgs: List[Image.Image] = []
    blur_imgs: List[Image.Image] = []

    for cm in crops_meta[:6]:
        img_idx = int(cm["image_idx"])
        norm_box = tuple(int(v) for v in cm["norm_box"])
        color = tuple(int(v) for v in cm["color"])
        header = str(cm["header_text"])
        orig = sess.orig_images[img_idx]
        if "pixel_box" in cm and len(cm["pixel_box"]) == 4:
            px_box = tuple(int(v) for v in cm["pixel_box"])
        else:
            px_box = norm_box_to_pixels(norm_box, orig.size[0], orig.size[1])
        raw_crop = orig.crop(px_box)
        resized = resize_keep_aspect(raw_crop, max_side=crop_max_side, min_side=crop_min_side)
        rec = CropRecord(
            region_id=str(cm["region_id"]),
            image_idx=img_idx,
            norm_box=norm_box,  # type: ignore[arg-type]
            pixel_box=px_box,  # type: ignore[arg-type]
            raw_size=raw_crop.size,
            out_size=resized.size,
            color=color,  # type: ignore[arg-type]
            header_text=header,
            image=stamp_crop_header(resized, header, color=color),  # type: ignore[arg-type]
            raw_crop_no_header=resized,
        )
        blur_im = sess.render_counterfactual_blur(rec)
        assert blur_im.size == rec.image.size, f"Size mismatch: {blur_im.size} vs {rec.image.size}"
        highres_imgs.append(rec.image)
        blur_imgs.append(blur_im)

    return list(sess.global_canvases), highres_imgs, blur_imgs


@torch.no_grad()
def _eval_target_logprob(
    model: Qwen2_5_VLForConditionalGeneration,
    processor: AutoProcessor,
    images: List[Image.Image],
    prompt_text: str,
    target_text: str,
    device: torch.device,
) -> Tuple[float, float]:
    """Single no-grad forward pass computing sum log p(target | images, prompt)."""
    content: List[Dict[str, Any]] = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": prompt_text})
    messages_prompt = [{"role": "user", "content": content}]
    prompt_str = processor.apply_chat_template(
        messages_prompt, tokenize=False, add_generation_prompt=True
    )
    if target_text.startswith("<answer>") and target_text.endswith("</answer>"):
        prompt_str = prompt_str + "<answer"
        target_text = ">" + target_text[len("<answer>") : -len("</answer>")].strip()
    full_str = prompt_str + target_text

    prompt_inputs = processor(
        text=[prompt_str], images=images, padding=False, return_tensors="pt"
    )
    full_inputs = processor(
        text=[full_str], images=images, padding=False, return_tensors="pt"
    )
    prompt_len = int(prompt_inputs["input_ids"].shape[1])
    full_ids = full_inputs["input_ids"][0].tolist()
    target_ids = full_ids[prompt_len:]
    if not target_ids:
        target_ids = processor.tokenizer.encode(target_text, add_special_tokens=False)
        prompt_len = len(full_ids) - len(target_ids)

    full_inputs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in full_inputs.items()
    }
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(**full_inputs, use_cache=False)
    return sequence_target_logprob_from_logits(out.logits, target_ids, prompt_len)


def _stratified_pick(records: List[Dict[str, Any]], total_n: int, seed: int) -> List[Dict[str, Any]]:
    if len(records) <= total_n:
        return list(records)
    rng = random.Random(seed)
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat[str(r["category"])].append(r)
    for pool in by_cat.values():
        rng.shuffle(pool)
    picked: List[Dict[str, Any]] = []
    cats = sorted(by_cat.keys())
    idx = 0
    while len(picked) < total_n and any(by_cat[c] for c in cats):
        c = cats[idx % len(cats)]
        if by_cat[c]:
            picked.append(by_cat[c].pop())
        idx += 1
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired Counterfactual Evidence Gain (Delta_CEG) audit.")
    parser.add_argument("--predictions-jsonl", type=str, required=True, help="TopoCanvas predictions JSONL with crops_meta")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default=os.environ.get("XLRS_ROOT", "datasets/XLRS-Bench-lite"))
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--n-correct", type=int, default=160)
    parser.add_argument("--n-incorrect", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--global-max-side", type=int, default=980)
    parser.add_argument("--crop-max-side", type=int, default=560)
    parser.add_argument("--crop-min-side", type=int, default=336)
    parser.add_argument("--fixed-indices-json", type=str, default="")
    parser.add_argument("--save-indices-json", type=str, default="")
    parser.add_argument("--use-xml-answer", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / f"{args.run_name}.jsonl"
    out_summary = out_dir / f"{args.run_name}_summary.json"

    all_recs: List[Dict[str, Any]] = []
    with Path(args.predictions_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_recs.append(json.loads(line))

    by_idx = {int(r["dataset_idx"]): r for r in all_recs}
    if args.fixed_indices_json and Path(args.fixed_indices_json).exists():
        fixed_ids = [int(x) for x in json.loads(Path(args.fixed_indices_json).read_text(encoding="utf-8"))]
        selected = [by_idx[i] for i in fixed_ids if i in by_idx and by_idx[i].get("used_zoom") and by_idx[i].get("crops_meta")]
        print(
            f"[CEG Audit] Paired fixed-index mode: {len(selected)}/{len(fixed_ids)} zoomed items matched",
            flush=True,
        )
    else:
        zoomed_correct = [r for r in all_recs if r.get("used_zoom") and r.get("crops_meta") and int(r["correct"]) == 1]
        zoomed_wrong = [r for r in all_recs if r.get("used_zoom") and r.get("crops_meta") and int(r["correct"]) == 0]
        selected = _stratified_pick(zoomed_correct, args.n_correct, args.seed) + _stratified_pick(
            zoomed_wrong, args.n_incorrect, args.seed + 1
        )
        print(
            f"[CEG Audit] Pool: zoomed_correct={len(zoomed_correct)}, zoomed_wrong={len(zoomed_wrong)} "
            f"-> evaluating {len(selected)} samples",
            flush=True,
        )
    if args.save_indices_json:
        Path(args.save_indices_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_indices_json).write_text(
            json.dumps([int(r["dataset_idx"]) for r in selected], indent=2), encoding="utf-8"
        )

    done_ids = set()
    existing_rows: List[Dict[str, Any]] = []
    if out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    done_ids.add(int(row["dataset_idx"]))
                    existing_rows.append(row)

    ds_obj = load_from_disk(args.data_dir)
    ds = ds_obj["train"] if hasattr(ds_obj, "keys") and "train" in ds_obj else ds_obj

    pending = [r for r in selected if int(r["dataset_idx"]) not in done_ids]
    if pending:
        processor = AutoProcessor.from_pretrained(
            args.model_path,
            min_pixels=256 * 28 * 28,
            max_pixels=1605632,
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="sdpa",
        )
        model.eval()
        device = next(model.parameters()).device

        t0 = time.time()
        with out_jsonl.open("a", encoding="utf-8") as f:
            for k, rec in enumerate(pending, start=1):
                ds_idx = int(rec["dataset_idx"])
                row = ds[ds_idx]
                orig_imgs = [ensure_rgb(im) for im in row["image"]]
                g_imgs, hi_crops, blur_crops = _reconstruct_crop_pairs(
                    orig_imgs,
                    rec["crops_meta"],
                    global_max_side=args.global_max_side,
                    crop_max_side=args.crop_max_side,
                    crop_min_side=args.crop_min_side,
                )
                gt_clean = rec["gt_answer"].strip()
                gt_fmt = " ".join(list(gt_clean)) if len(gt_clean) > 1 else gt_clean
                if args.use_xml_answer:
                    summary_txt = f"Lossless high-resolution crops retrieved ({len(hi_crops)} region(s))."
                    ceg_prompt = build_topocanvas_round1_prompt(row, summary_txt, allow_deep_zoom=False)
                    target_str = "<answer>" + gt_fmt + "</answer>"
                else:
                    base_q = format_official_bare_prompt(row)
                    ceg_prompt = (
                        "The first image(s) show the global overview with [0..1000] grid; the following "
                        "cropped image(s) inspect the selected region(s).\n" + base_q
                    )
                    target_str = " " + gt_fmt

                lp_hi, prob_hi = _eval_target_logprob(
                    model, processor, g_imgs + hi_crops, ceg_prompt, target_str, device
                )
                lp_bl, prob_bl = _eval_target_logprob(
                    model, processor, g_imgs + blur_crops, ceg_prompt, target_str, device
                )
                delta = compute_delta_ceg_from_logprobs(lp_hi, lp_bl)
                lp_ov, prob_ov, delta_zoom = None, None, None
                if args.use_xml_answer:
                    ov_prompt = build_topocanvas_round1_prompt(
                        row, "No zoomed crops provided; answer from global overview only.", allow_deep_zoom=False
                    )
                    lp_ov, prob_ov = _eval_target_logprob(
                        model, processor, g_imgs, ov_prompt, target_str, device
                    )
                    delta_zoom = compute_delta_ceg_from_logprobs(lp_hi, lp_ov)
                out_row = {
                    "dataset_idx": ds_idx,
                    "index": int(rec["index"]),
                    "category": rec["category"],
                    "short_task": SUBTASK_SHORT_NAMES.get(rec["category"], rec["category"]),
                    "correct": int(rec["correct"]),
                    "gt_answer": rec["gt_answer"],
                    "pred_answer": rec["pred_answer"],
                    "n_crops": len(hi_crops),
                    "primitives_used": rec.get("primitives_used", []),
                    "logprob_highres": round(lp_hi, 5),
                    "logprob_blur": round(lp_bl, 5),
                    "prob_highres": round(prob_hi, 5),
                    "prob_blur": round(prob_bl, 5),
                    "delta_ceg": round(delta, 5),
                }
                if delta_zoom is not None and lp_ov is not None and prob_ov is not None:
                    out_row["logprob_overview"] = round(lp_ov, 5)
                    out_row["prob_overview"] = round(prob_ov, 5)
                    out_row["delta_ceg_total_zoom"] = round(delta_zoom, 5)
                    out_row["delta_ceg_loc_only"] = round(lp_bl - lp_ov, 5)
                f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                f.flush()
                existing_rows.append(out_row)

                if k % 25 == 0 or k == len(pending):
                    rate = k / max(1e-6, time.time() - t0)
                    eta = (len(pending) - k) / max(1e-6, rate) / 60.0
                    print(f"[CEG Audit] {k}/{len(pending)} ({rate:.2f} samp/s, ETA {eta:.1f}m)", flush=True)

    correct_rows = [r for r in existing_rows if int(r["correct"]) == 1]
    wrong_rows = [r for r in existing_rows if int(r["correct"]) == 0]

    per_subtask: Dict[str, Any] = {}
    by_short: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in correct_rows:
        by_short[str(r["short_task"])].append(r)
    for st, rows in sorted(by_short.items()):
        per_subtask[st] = summarize_ceg_diagnostics(
            [x["delta_ceg"] for x in rows],
            [x["prob_highres"] for x in rows],
            [x["prob_blur"] for x in rows],
        )

    box_tasks = {"OCC", "OCL", "OMS"}
    open_all = [r for r in existing_rows if str(r.get("short_task", "")) not in box_tasks]
    box_all = [r for r in existing_rows if str(r.get("short_task", "")) in box_tasks]
    open_corr = [r for r in correct_rows if str(r.get("short_task", "")) not in box_tasks]
    box_corr = [r for r in correct_rows if str(r.get("short_task", "")) in box_tasks]

    def _pack_split(rows_sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows_sub:
            return {"n": 0}
        out_s: Dict[str, Any] = {
            "delta_res_hi_vs_blur": summarize_ceg_diagnostics(
                [x["delta_ceg"] for x in rows_sub],
                [x["prob_highres"] for x in rows_sub],
                [x["prob_blur"] for x in rows_sub],
            )
        }
        if "delta_ceg_total_zoom" in rows_sub[0]:
            out_s["delta_total_hi_vs_overview"] = summarize_ceg_diagnostics(
                [x["delta_ceg_total_zoom"] for x in rows_sub],
                [x["prob_highres"] for x in rows_sub],
                [x["prob_overview"] for x in rows_sub],
            )
            out_s["delta_loc_blur_vs_overview"] = summarize_ceg_diagnostics(
                [x["delta_ceg_loc_only"] for x in rows_sub],
                [x["prob_blur"] for x in rows_sub],
                [x["prob_overview"] for x in rows_sub],
            )
        return out_s

    summary = {
        "run_name": args.run_name,
        "model_path": args.model_path,
        "predictions_jsonl": args.predictions_jsonl,
        "n_evaluated": len(existing_rows),
        "partitioned_splits": {
            "all_evaluated": _pack_split(existing_rows),
            "open_nobox_all": _pack_split(open_all),
            "open_nobox_correct": _pack_split(open_corr),
            "explicit_box_all": _pack_split(box_all),
            "explicit_box_correct": _pack_split(box_corr),
            "all_correct": _pack_split(correct_rows),
            "all_incorrect": _pack_split(wrong_rows),
        },
        "zoomed_correct_summary": summarize_ceg_diagnostics(
            [x["delta_ceg"] for x in correct_rows],
            [x["prob_highres"] for x in correct_rows],
            [x["prob_blur"] for x in correct_rows],
        ),
        "zoomed_incorrect_summary": summarize_ceg_diagnostics(
            [x["delta_ceg"] for x in wrong_rows],
            [x["prob_highres"] for x in wrong_rows],
            [x["prob_blur"] for x in wrong_rows],
        ),
        "per_subtask_correct": per_subtask,
        "top_genuine_rescues": sorted(correct_rows, key=lambda x: x["delta_ceg"], reverse=True)[:15],
        "top_lucky_guesses": sorted(correct_rows, key=lambda x: x["delta_ceg"])[:15],
    }
    _atomic_write_json(out_summary, summary)
    print(f"[CEG Audit] Summary -> {out_summary}", flush=True)
    print(json.dumps(summary["zoomed_correct_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
