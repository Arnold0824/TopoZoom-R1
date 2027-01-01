#!/usr/bin/env python3
"""Stage-2 Counterfactual Evidence Gain GRPO (CEG-GRPO) trainer for TopoZoom-R1.

Split-GPU on-policy unbiased Dr.GRPO architecture:
  - GPU 0 (cuda:0): Trainable Policy Actor (Qwen2.5-VL-7B + LoRA, bf16 + SDPA)
      Generates G on-policy one-round TopoCanvas rollouts per query (adaptive Round-0 choice
      between direct <answer> vs <tool_call> {zoom_multi | scan_grid} + Round-1 grounded answer)
      and applies unbiased Dr.GRPO (fixed token-normalization denominator) with k3 KL
      regularization across both rounds.
  - GPU 1 (cuda:1): Frozen Reference Model (Stage-1 SFT merged checkpoint, bf16 eval)
      Computes:
        (1) Counterfactual Evidence Gain Delta_CEG(tau):
              log p_ref(y* | global, highres_crops, q) - log p_ref(y* | global, q)
            using BPE-safe `<answer` / `>y*` conditioning.
        (2) Reference token log-probabilities for k3 KL regularization.

Composite reward (src/topozoom/ceg_metric.py):
  R(tau) = R_ans + 0.15 * R_fmt
         + alpha_evid * I[R_ans > 0 and zoomed] * tanh(max(0, Delta_CEG - 0.05) / 0.50)
         - lambda_cost * K_visual_tokens
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from PIL import Image, ImageFilter
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, get_cosine_schedule_with_warmup

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from topozoom.ceg_metric import (  # noqa: E402
    CEGRewardConfig,
    compute_ceg_grpo_reward,
    sequence_target_logprob_from_logits,
)
from topozoom.eval_protocol import extract_answer_from_response, score_prediction  # noqa: E402
from topozoom.prompts import (  # noqa: E402
    build_topocanvas_round0_prompt,
    build_topocanvas_round1_prompt,
    question_mentions_pixel_box,
)
from topozoom.topocanvas import TopoCanvasSession, ensure_rgb, parse_zoom_action  # noqa: E402


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _make_user_msg(n_images: int, text: str) -> Dict[str, Any]:
    return {"role": "user", "content": [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": text}]}


def _blur_counterfactual(img: Image.Image, radius: float = 14.0) -> Image.Image:
    """Destructive Gaussian blur preserving exact image dimensions and token count."""
    w, h = img.size
    small = img.resize((max(8, w // 12), max(8, h // 12)), Image.Resampling.BILINEAR)
    back = small.resize((w, h), Image.Resampling.BILINEAR)
    return back.filter(ImageFilter.GaussianBlur(radius=radius))


def _check_format_reward(
    text: str,
    zoomed: bool,
    tool_status: str,
    pred_answer: str,
    had_tool_attempt: bool = False,
) -> float:
    has_ans_tags = ("<answer>" in text.lower()) and ("</answer>" in text.lower())
    if not pred_answer or not has_ans_tags:
        return 0.0
    if (zoomed or had_tool_attempt) and tool_status != "valid":
        return 0.0
    return 1.0


def _compute_k3_kl_and_pg_loss(
    cur_lps: torch.Tensor,
    ref_lps: torch.Tensor,
    adv: float,
    const_norm_len: float = 48.0,
    kl_beta: float = 0.04,
) -> Tuple[torch.Tensor, float, float]:
    """Unbiased Dr.GRPO constant-denominator policy gradient with k3 KL penalty."""
    denom = float(max(1.0, const_norm_len))
    adv_clipped = max(-2.0, min(2.0, float(adv)))
    log_ratio = (ref_lps - cur_lps).clamp(-10.0, 10.0)
    kl_per_tok = (torch.exp(log_ratio) - log_ratio - 1.0).mean()
    pg_loss = -(adv_clipped * cur_lps.sum() / denom)
    total_loss = pg_loss + float(kl_beta) * kl_per_tok
    return total_loss, float(pg_loss.detach().item()), float(kl_per_tok.detach().item())


def _set_actor_gen_mode(actor_model: Any, for_generation: bool) -> None:
    """Safely toggle gradient checkpointing and KV-cache across PEFT + Qwen2.5-VL wrappers."""
    base = getattr(actor_model, "base_model", actor_model)
    inner = getattr(base, "model", base)
    if for_generation:
        if hasattr(actor_model, "gradient_checkpointing_disable"):
            actor_model.gradient_checkpointing_disable()
        if hasattr(inner, "gradient_checkpointing_disable"):
            inner.gradient_checkpointing_disable()
        if hasattr(actor_model, "config"):
            actor_model.config.use_cache = True
        if hasattr(inner, "config"):
            inner.config.use_cache = True
        actor_model.eval()
    else:
        if hasattr(actor_model, "config"):
            actor_model.config.use_cache = False
        if hasattr(inner, "config"):
            inner.config.use_cache = False
        if hasattr(actor_model, "gradient_checkpointing_enable"):
            actor_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        actor_model.train()


def _build_rl_prompt_pool(
    open_pool_jsonl: Path,
    calibration_jsonl: Optional[Path],
    max_queries: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Build stratified verifiable MCQ RL prompt pool strictly disjoint from calibration stems."""
    rng = random.Random(seed)
    val_stems: set[str] = set()
    if calibration_jsonl is not None and calibration_jsonl.exists():
        with open(calibration_jsonl, "r", encoding="utf-8") as vf:
            for ln in vf:
                if ln.strip():
                    vr = json.loads(ln)
                    for im in vr.get("images") or []:
                        val_stems.add(Path(im).stem)

    by_bucket: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    excluded_val = 0

    with open(open_pool_jsonl, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            gt = str(r.get("gt_answer", "")).strip()
            imgs = list(r.get("images") or [])
            if not gt or not imgs:
                continue
            if val_stems and any(Path(im).stem in val_stems for im in imgs):
                excluded_val += 1
                continue
            q = str(r["question"])
            q_lo = q.lower()
            b_name = str(r.get("bucket", "other"))
            is_mo = (
                ("more than one" in q_lo)
                or ("select the options" in q_lo)
                or ("select all" in q_lo)
                or ("answer(s)" in q_lo)
                or ("types of land use" in q_lo)
            )
            by_bucket[b_name].append(
                {
                    "id": f"geo_{r['geo_idx']}",
                    "bucket": b_name,
                    "images": imgs,
                    "question": q,
                    "multi-choice options": [],
                    "category": b_name,
                    "gt_answer": gt,
                    "is_multi_option": is_mo,
                }
            )
    if val_stems:
        print(
            f"[CEG-GRPO] Calibration stem guard: excluded={excluded_val} rows (cal_stems={len(val_stems)})",
            flush=True,
        )

    quotas = {
        "spatial_rel": 120,
        "route_planning": 100,
        "counting": 130,
        "land_use": 100,
        "change_det": 120,
        "other_reasoning": 100,
    }
    selected: List[Dict[str, Any]] = []
    for b, lim in quotas.items():
        pool = by_bucket.get(b, [])
        if not pool:
            continue
        rng.shuffle(pool)
        hi_res: List[Dict[str, Any]] = []
        med_res: List[Dict[str, Any]] = []
        for item in pool[: max(lim * 8, 600)]:
            try:
                with Image.open(item["images"][0]) as im:
                    mx = max(im.size)
            except Exception:
                continue
            item["orig_max_side"] = int(mx)
            if mx >= 1500:
                hi_res.append(item)
            else:
                med_res.append(item)
            if len(hi_res) >= lim:
                break
        chosen = hi_res[:lim]
        if len(chosen) < lim and med_res:
            chosen.extend(med_res[: lim - len(chosen)])
        if len(chosen) < lim and chosen and b in ("land_use", "change_det"):
            chosen = (chosen * 2)[:lim]
        selected.extend(chosen)

    rng.shuffle(selected)
    return selected[:max_queries]


def _build_counterfactual_blur_images(
    sess: TopoCanvasSession,
    obs: Any,
    include_minimap: bool,
    max_count: int,
) -> List[Image.Image]:
    """Build pixel-matched blurred counterfactual images aligned slot-for-slot with obs.images()."""
    blur_new: List[Image.Image] = [sess.render_counterfactual_blur(rec) for rec in obs.records]
    if include_minimap and obs.minimap is not None:
        blur_new.append(obs.minimap)
    return blur_new[:max_count]


def _format_gt_for_xml(gt_answer: str) -> str:
    """Format ground-truth label identically to SFT and evaluation prompts."""
    gt_clean = "".join(ch for ch in str(gt_answer).strip().upper() if ch in "ABCDEF")
    if not gt_clean:
        return ""
    return " ".join(list(gt_clean)) if len(gt_clean) > 1 else gt_clean


@torch.no_grad()
def _score_ref_choice_logprob(
    ref_model: Any,
    processor: Any,
    ref_device: torch.device,
    imgs_list: List[Image.Image],
    prompt_text: str,
    gt_answer: str,
) -> float:
    """BPE-safe XML log-prob `log p_ref(>gt_fmt | imgs_list, prompt + '<answer')`."""
    gt_fmt = _format_gt_for_xml(gt_answer)
    if not gt_fmt:
        return 0.0
    msgs = [_make_user_msg(len(imgs_list), prompt_text)]
    prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "<answer"
    full_str = prompt_str + ">" + gt_fmt
    prompt_in = processor(text=[prompt_str], images=imgs_list, return_tensors="pt")
    full_in = processor(text=[full_str], images=imgs_list, return_tensors="pt")
    prompt_len = int(prompt_in["input_ids"].shape[1])
    full_ids = full_in["input_ids"][0].tolist()
    target_ids = full_ids[prompt_len:]
    if not target_ids:
        target_ids = processor.tokenizer.encode(">" + gt_fmt, add_special_tokens=False)
        prompt_len = len(full_ids) - len(target_ids)
    if not target_ids:
        return 0.0
    full_in = {k: v.to(ref_device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in full_in.items()}
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = ref_model(**full_in, use_cache=False).logits
    sum_lp, _ = sequence_target_logprob_from_logits(logits, target_ids, prompt_len)
    return float(sum_lp)


@torch.no_grad()
def _compute_ref_delta_ceg(
    ref_model: Any,
    processor: Any,
    ref_device: torch.device,
    global_imgs: List[Image.Image],
    crop_imgs: List[Image.Image],
    round1_prompt: str,
    gt_answer: str,
    cached_lp_overview: float,
) -> float:
    """Counterfactual visual evidence gain over the downscaled global overview."""
    if not crop_imgs:
        return 0.0
    hi_imgs = global_imgs + crop_imgs
    lp_hi = _score_ref_choice_logprob(ref_model, processor, ref_device, hi_imgs, round1_prompt, gt_answer)
    return float(lp_hi - cached_lp_overview)


def _turn_token_logprobs(
    model: Any,
    processor: Any,
    device: torch.device,
    imgs: List[Image.Image],
    user_prompt: str,
    assistant_text: str,
    require_grad: bool,
) -> Tuple[torch.Tensor, int]:
    """Compute per-token log-probabilities strictly over generated assistant tokens."""
    msgs_prompt = [_make_user_msg(len(imgs), user_prompt)]
    msgs_full = msgs_prompt + [{"role": "assistant", "content": assistant_text}]
    prompt_str = processor.apply_chat_template(msgs_prompt, tokenize=False, add_generation_prompt=True)
    full_str = processor.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False)
    prompt_in = processor(text=[prompt_str], images=imgs, return_tensors="pt")
    full_in = processor(text=[full_str], images=imgs, return_tensors="pt")
    prompt_len = int(prompt_in["input_ids"].shape[1])
    total_len = int(full_in["input_ids"].shape[1])
    n_gen = total_len - prompt_len
    if n_gen <= 0:
        return torch.zeros(1, device=device, requires_grad=require_grad), 0

    full_in = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in full_in.items()}
    ctx = torch.enable_grad() if require_grad else torch.no_grad()
    with ctx:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**full_in).logits
        shift_logits = logits[0, prompt_len - 1 : total_len - 1, :].float()
        target_ids = full_in["input_ids"][0, prompt_len:total_len]
        log_probs = F.log_softmax(shift_logits, dim=-1)
        tok_lps = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    return tok_lps, n_gen


@torch.no_grad()
def _generate_group_completions(
    actor_model: Any,
    processor: Any,
    device: torch.device,
    imgs: List[Image.Image],
    user_prompt: str,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> List[str]:
    """Generate G completions for a single visual prompt on the actor GPU."""
    msgs = [_make_user_msg(len(imgs), user_prompt)]
    prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt_str], images=imgs, return_tensors="pt")
    inputs = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[1])

    _set_actor_gen_mode(actor_model, for_generation=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_ids = actor_model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=group_size,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
        )

    texts: List[str] = []
    for i in range(out_ids.shape[0]):
        gen_ids = out_ids[i, prompt_len:]
        txt = processor.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        texts.append(txt)
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 CEG-GRPO RL for TopoZoom-R1.")
    parser.add_argument("--sft-model-path", required=True, help="Merged Stage-1 SFT checkpoint path")
    parser.add_argument("--open-pool-jsonl", required=True, help="Zero-leakage open-scene training pool JSONL")
    parser.add_argument("--calibration-jsonl", default="", help="Optional disjoint calibration JSONL for stem guard")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--merge-output-dir", default="")
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--max-queries", type=int, default=240)
    parser.add_argument("--group-size", type=int, default=4, help="G rollouts per query")
    parser.add_argument("--grad-accum-queries", type=int, default=4, help="Optimizer step every N non-zero-var queries")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--const-norm-len", type=float, default=48.0, help="Fixed Dr.GRPO token denominator")
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--alpha-evid", type=float, default=0.35, help="Set 0.0 for Outcome-GRPO ablation")
    parser.add_argument("--lambda-cost", type=float, default=0.02)
    parser.add_argument("--save-every-steps", type=int, default=20)
    parser.add_argument("--dry-run-steps", type=int, default=0, help=">0 runs N optimizer steps and exits")
    args = parser.parse_args()

    _seed_everything(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    actor_dev = torch.device("cuda:0")
    ref_dev = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")
    reward_cfg = CEGRewardConfig(alpha_evid=args.alpha_evid, lambda_cost=args.lambda_cost)

    print(
        f"[CEG-GRPO] Init | actor={actor_dev} ref={ref_dev} G={args.group_size} "
        f"lr={args.lr} kl_beta={args.kl_beta} alpha_evid={args.alpha_evid} lambda_cost={args.lambda_cost}",
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(
        args.sft_model_path,
        min_pixels=256 * 28 * 28,
        max_pixels=1024 * 28 * 28,
    )

    actor = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.sft_model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    actor.config.use_cache = False
    actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    actor.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
    )
    actor = get_peft_model(actor, lora_cfg).to(actor_dev)

    ref_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.sft_model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(ref_dev)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    cal_path = Path(args.calibration_jsonl) if args.calibration_jsonl else None
    queries = _build_rl_prompt_pool(Path(args.open_pool_jsonl), cal_path, args.max_queries, args.seed)
    if cal_path is not None and cal_path.exists():
        cal_stems = {
            Path(im).stem
            for ln in cal_path.open("r", encoding="utf-8")
            if ln.strip()
            for im in (json.loads(ln).get("images") or [])
        }
        rl_stems = {Path(im).stem for q in queries for im in q["images"]}
        assert not (cal_stems & rl_stems), f"Calibration stem overlap detected in RL pool: {len(cal_stems & rl_stems)}"
    print(f"[CEG-GRPO] Loaded {len(queries)} zero-overlap RL queries: {dict(Counter(q['bucket'] for q in queries))}", flush=True)

    trainable_params = [param for param in actor.parameters() if param.requires_grad]
    est_total_steps = args.dry_run_steps if args.dry_run_steps > 0 else max(1, len(queries) // args.grad_accum_queries)
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95), fused=True)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(0.05 * est_total_steps)), est_total_steps)

    t0 = time.time()
    opt_step = 0
    accum_q = 0
    skipped_zero_var = 0
    metrics_hist: List[Dict[str, Any]] = []
    window_stats: Dict[str, List[float]] = defaultdict(list)

    actor.train()
    optimizer.zero_grad(set_to_none=True)

    for q_idx, item in enumerate(queries):
        try:
            orig_imgs = []
            for img_path in item["images"]:
                with Image.open(img_path) as im:
                    im.load()
                    orig_imgs.append(ensure_rgb(im).copy())
            max_side = max(max(im.size) for im in orig_imgs)
            eff_global_max = min(980, max(512, max_side // 2))
            sess = TopoCanvasSession(orig_imgs, global_max_side=eff_global_max, crop_max_side=560, draw_grid=True)
        except Exception:
            continue

        global_imgs = list(sess.global_canvases)
        round0_prompt = build_topocanvas_round0_prompt(item, sess.orig_sizes, allow_direct_answer=True)
        has_px = question_mentions_pixel_box(item["question"], item.get("multi-choice options"))

        r0_texts = _generate_group_completions(
            actor,
            processor,
            actor_dev,
            global_imgs,
            round0_prompt,
            group_size=args.group_size,
            max_new_tokens=96,
            temperature=args.temperature,
            top_p=args.top_p,
        )

        cached_lp_ov: Optional[float] = None
        trajs: List[Dict[str, Any]] = []
        for txt0 in r0_texts:
            had_tool = "<tool_call>" in txt0.lower()
            act, st = parse_zoom_action(txt0, question_has_pixel_coords=has_px)
            if act is not None and st == "valid":
                try:
                    want_mm = (not act.pixel_boxes) and (len(act.boxes) >= 2)
                    obs = sess.execute_action(act, include_minimap=want_mm, allow_multi=True)
                    new_imgs = obs.images(include_minimap=want_mm)[: max(1, 10 - len(global_imgs))]
                    all_imgs = global_imgs + new_imgs
                    round1_prompt = build_topocanvas_round1_prompt(item, obs.summary_text, allow_deep_zoom=False)
                    txt1 = _generate_group_completions(
                        actor,
                        processor,
                        actor_dev,
                        all_imgs,
                        round1_prompt,
                        group_size=1,
                        max_new_tokens=96,
                        temperature=args.temperature,
                        top_p=args.top_p,
                    )[0]
                    pred = extract_answer_from_response(txt1, multi_option=item["is_multi_option"], official_bare=False)
                    r_ans = float(score_prediction(pred, item["gt_answer"]))
                    r_fmt = _check_format_reward(txt1, zoomed=True, tool_status=st, pred_answer=pred, had_tool_attempt=True)
                    if r_ans > 0.0 and args.alpha_evid > 0.0:
                        if cached_lp_ov is None:
                            ov_prompt = build_topocanvas_round1_prompt(
                                item,
                                "No zoomed crops provided; answer from global overview only.",
                                allow_deep_zoom=False,
                            )
                            cached_lp_ov = _score_ref_choice_logprob(
                                ref_model, processor, ref_dev, global_imgs, ov_prompt, item["gt_answer"]
                            )
                        delta_ceg = _compute_ref_delta_ceg(
                            ref_model,
                            processor,
                            ref_dev,
                            global_imgs,
                            new_imgs,
                            round1_prompt,
                            item["gt_answer"],
                            cached_lp_overview=cached_lp_ov,
                        )
                    else:
                        delta_ceg = 0.0
                    k_cost = 0.45 * len(new_imgs)
                    rew = compute_ceg_grpo_reward(r_ans, r_fmt, delta_ceg, k_cost, cfg=reward_cfg)
                    trajs.append(
                        {
                            "zoomed": True,
                            "r0_imgs": global_imgs,
                            "r0_prompt": round0_prompt,
                            "r0_text": txt0,
                            "r1_imgs": all_imgs,
                            "r1_prompt": round1_prompt,
                            "r1_text": txt1,
                            "reward": rew["total_reward"],
                            "r_ans": r_ans,
                            "delta_ceg": delta_ceg,
                        }
                    )
                    continue
                except Exception:
                    pass

            pred = extract_answer_from_response(txt0, multi_option=item["is_multi_option"], official_bare=False)
            r_ans = float(score_prediction(pred, item["gt_answer"]))
            r_fmt = _check_format_reward(txt0, zoomed=False, tool_status=st, pred_answer=pred, had_tool_attempt=had_tool)
            rew = compute_ceg_grpo_reward(r_ans, r_fmt, delta_ceg=0.0, k_tokens_cost=0.0, cfg=reward_cfg)
            trajs.append(
                {
                    "zoomed": False,
                    "r0_imgs": global_imgs,
                    "r0_prompt": round0_prompt,
                    "r0_text": txt0,
                    "r1_imgs": None,
                    "r1_prompt": "",
                    "r1_text": "",
                    "reward": rew["total_reward"],
                    "r_ans": r_ans,
                    "delta_ceg": 0.0,
                }
            )

        _set_actor_gen_mode(actor, for_generation=False)

        rews = torch.tensor([t["reward"] for t in trajs], dtype=torch.float32)
        mean_r = float(rews.mean().item())
        std_r = float(rews.std().item())
        window_stats["mean_reward"].append(mean_r)
        window_stats["acc"].append(sum(t["r_ans"] for t in trajs) / len(trajs))
        window_stats["zoom_rate"].append(sum(1.0 for t in trajs if t["zoomed"]) / len(trajs))
        pos_cegs = [t["delta_ceg"] for t in trajs if t["zoomed"] and t["r_ans"] > 0]
        if pos_cegs:
            window_stats["delta_ceg"].extend(pos_cegs)

        if std_r < 1e-3:
            skipped_zero_var += 1
            continue

        advs = [float(r) - mean_r for r in rews.tolist()]

        q_loss_val = 0.0
        q_kl_val = 0.0
        valid_turns = 0
        scale = 1.0 / float(len(trajs) * args.grad_accum_queries)

        for traj, adv in zip(trajs, advs):
            turns = [(traj["r0_imgs"], traj["r0_prompt"], traj["r0_text"])]
            if traj["zoomed"] and traj["r1_text"]:
                turns.append((traj["r1_imgs"], traj["r1_prompt"], traj["r1_text"]))

            for t_imgs, t_prompt, t_text in turns:
                if not t_text:
                    continue
                cur_lps, n_gen = _turn_token_logprobs(
                    actor, processor, actor_dev, t_imgs, t_prompt, t_text, require_grad=True
                )
                if n_gen == 0:
                    continue
                ref_lps, n_ref = _turn_token_logprobs(
                    ref_model, processor, ref_dev, t_imgs, t_prompt, t_text, require_grad=False
                )
                if n_ref != n_gen:
                    min_n = min(n_gen, n_ref)
                    cur_lps = cur_lps[:min_n]
                    ref_lps = ref_lps[:min_n]
                ref_lps = ref_lps.to(actor_dev)
                turn_loss, pg_v, kl_v = _compute_k3_kl_and_pg_loss(
                    cur_lps, ref_lps, adv, const_norm_len=args.const_norm_len, kl_beta=args.kl_beta
                )
                if kl_v > 0.30:
                    turn_loss, pg_v, kl_v = _compute_k3_kl_and_pg_loss(
                        cur_lps, ref_lps, adv * 0.25, const_norm_len=args.const_norm_len, kl_beta=args.kl_beta * 2.0
                    )
                (turn_loss * scale).backward()
                q_loss_val += pg_v
                q_kl_val += kl_v
                valid_turns += 1

        if valid_turns > 0:
            accum_q += 1
            window_stats["pg_loss"].append(q_loss_val / valid_turns)
            window_stats["kl"].append(q_kl_val / valid_turns)

        if accum_q >= args.grad_accum_queries:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            accum_q = 0
            opt_step += 1

            elapsed_m = (time.time() - t0) / 60.0
            peak0 = torch.cuda.max_memory_allocated(actor_dev) / (1024**3)
            peak1 = torch.cuda.max_memory_allocated(ref_dev) / (1024**3)
            rec = {
                "step": opt_step,
                "q_idx": q_idx + 1,
                "mean_reward": round(sum(window_stats["mean_reward"]) / max(1, len(window_stats["mean_reward"])), 4),
                "acc": round(100.0 * sum(window_stats["acc"]) / max(1, len(window_stats["acc"])), 2),
                "zoom_rate_pct": round(100.0 * sum(window_stats["zoom_rate"]) / max(1, len(window_stats["zoom_rate"])), 1),
                "mean_delta_ceg": round(sum(window_stats["delta_ceg"]) / max(1, len(window_stats["delta_ceg"])), 4)
                if window_stats["delta_ceg"]
                else 0.0,
                "kl": round(sum(window_stats["kl"]) / max(1, len(window_stats["kl"])), 4),
                "grad_norm": round(grad_norm, 3),
                "skipped_zero_var": skipped_zero_var,
                "vram0_gib": round(peak0, 1),
                "vram1_gib": round(peak1, 1),
                "elapsed_min": round(elapsed_m, 2),
            }
            metrics_hist.append(rec)
            print(
                f"[CEG-GRPO step {opt_step}/{est_total_steps}] q={q_idx + 1} rew={rec['mean_reward']:.3f} "
                f"acc={rec['acc']:.1f}% zoom={rec['zoom_rate_pct']:.1f}% dCEG={rec['mean_delta_ceg']:.3f} "
                f"kl={rec['kl']:.4f} gnorm={rec['grad_norm']:.2f} vram={rec['vram0_gib']}G/{rec['vram1_gib']}G",
                flush=True,
            )
            window_stats.clear()
            (out_dir / "ceg_grpo_metrics.json").write_text(json.dumps({"history": metrics_hist}, indent=2), encoding="utf-8")

            if args.save_every_steps > 0 and opt_step % args.save_every_steps == 0:
                ckpt = out_dir / f"checkpoint-step{opt_step}"
                actor.save_pretrained(ckpt)
                processor.save_pretrained(ckpt)
                print(f"[CEG-GRPO] Saved checkpoint -> {ckpt}", flush=True)

            if args.dry_run_steps > 0 and opt_step >= args.dry_run_steps:
                break

        if (q_idx + 1) % 25 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    if accum_q > 0 and (args.dry_run_steps == 0 or opt_step < args.dry_run_steps):
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        opt_step += 1
        print(f"[CEG-GRPO] Flushed trailing batch ({accum_q} queries) -> step={opt_step} gnorm={grad_norm:.2f}", flush=True)

    final_lora = out_dir / "lora_final"
    actor.save_pretrained(final_lora)
    processor.save_pretrained(final_lora)
    print(f"[CEG-GRPO] Saved final LoRA adapter -> {final_lora}", flush=True)

    if args.merge_output_dir and args.dry_run_steps == 0:
        del ref_model
        gc.collect()
        torch.cuda.empty_cache()
        merge_p = Path(args.merge_output_dir)
        merge_p.mkdir(parents=True, exist_ok=True)
        print(f"[CEG-GRPO] Merging LoRA weights -> {merge_p}...", flush=True)
        merged = actor.merge_and_unload()
        merged.save_pretrained(merge_p, safe_serialization=True)
        processor.save_pretrained(merge_p)
        print(f"[CEG-GRPO] Merged RL checkpoint ready -> {merge_p}", flush=True)


if __name__ == "__main__":
    main()
