#!/usr/bin/env python3
"""Stage-1 LoRA supervised fine-tuning (SFT) trainer for TopoZoom-R1.

Key properties:
- Masks labels (-100) on all user, system, and visual prompt tokens; computes
  cross-entropy loss strictly on assistant reply tokens.
- Supports text-only Earth-science QA and multi-image TopoCanvas conversations
  (coordinate-indexed grounding, dual-scale pixel zoom, multi-region/grid/bitemporal traces).
- Uses bf16 + SDPA + gradient checkpointing (use_reentrant=False) + fused AdamW + cosine schedule.
- Saves LoRA adapters and optionally merges weights into a standalone bf16 checkpoint for vLLM.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, get_cosine_schedule_with_warmup

Image.MAX_IMAGE_PIXELS = None


def _setup_dist() -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, local_rank, world_size
    torch.cuda.set_device(0)
    return 0, 0, 1


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TopoZoomSFTDataset(Dataset):
    """Loads pre-built JSONL SFT conversations (image paths and role/content messages)."""

    def __init__(self, jsonl_path: str, max_samples: int = 0) -> None:
        rows: List[Dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if max_samples > 0:
            rows = rows[:max_samples]
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.rows[idx]


def _find_assistant_spans(
    input_ids: List[int],
    im_start_id: int,
    im_end_id: int,
    assistant_tok_ids: List[int],
) -> List[tuple[int, int]]:
    """Find (start, end) token index spans of assistant reply tokens (including <|im_end|>)."""
    spans: List[tuple[int, int]] = []
    n = len(input_ids)
    a_len = len(assistant_tok_ids)
    i = 0
    while i < n:
        if input_ids[i] == im_start_id and input_ids[i + 1 : i + 1 + a_len] == assistant_tok_ids:
            start = i + 1 + a_len
            if start < n and input_ids[start] != im_end_id:
                j = start
                while j < n and input_ids[j] != im_end_id:
                    j += 1
                end = min(n, j + 1)
                spans.append((start, end))
                i = end
                continue
        i += 1
    return spans


class TopoZoomCollator:
    """Tokenizes a single multimodal or text example per micro-batch (zero padding overhead)."""

    def __init__(self, processor: Any, max_seq_len: int = 4096) -> None:
        self.processor = processor
        self.max_seq_len = max_seq_len
        tok = processor.tokenizer
        self.im_start_id = tok.convert_tokens_to_ids("<|im_start|>")
        self.im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
        self.assistant_prefix_ids = tok.encode("assistant\n", add_special_tokens=False)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        assert len(batch) == 1, "Use micro_batch_size=1 with gradient accumulation for variable-resolution VLMs."
        rec = batch[0]
        messages = rec["messages"]
        img_paths = rec.get("images", [])
        pil_images: Optional[List[Image.Image]] = None
        if img_paths:
            pil_images = []
            for p in img_paths:
                with Image.open(p) as im:
                    pil_images.append(im.convert("RGB"))

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        if pil_images:
            inputs = self.processor(
                text=[text],
                images=pil_images,
                padding=False,
                return_tensors="pt",
            )
        else:
            inputs = self.processor(
                text=[text],
                padding=False,
                return_tensors="pt",
            )

        input_ids = inputs["input_ids"][0]
        if input_ids.shape[0] > self.max_seq_len and not pil_images:
            inputs["input_ids"] = inputs["input_ids"][:, : self.max_seq_len]
            inputs["attention_mask"] = inputs["attention_mask"][:, : self.max_seq_len]
            input_ids = inputs["input_ids"][0]

        ids_list = input_ids.tolist()
        labels = torch.full_like(input_ids, fill_value=-100)
        spans = _find_assistant_spans(
            ids_list, self.im_start_id, self.im_end_id, self.assistant_prefix_ids
        )
        for s, e in spans:
            labels[s:e] = input_ids[s:e]
        inputs["labels"] = labels.unsqueeze(0)
        inputs["_n_supervised_tokens"] = int((labels != -100).sum().item())
        return inputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1 Balanced LoRA SFT for TopoZoom-R1.")
    parser.add_argument("--model-path", default=os.environ.get("BASE_MODEL_PATH", "Qwen/Qwen2.5-VL-7B-Instruct"))
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--val-jsonl", default="", help="Optional disjoint calibration split JSONL for zero-overlap guard")
    parser.add_argument("--geollava-index-json", default="", help="Optional GeoLLaVA metadata JSON for hashed cache stem resolution")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--no-grad-ckpt", action="store_true", help="Disable gradient checkpointing when VRAM permits")
    parser.add_argument("--merge-output-dir", default="")
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-seq-len", type=int, default=6144)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every-steps", type=int, default=250)
    parser.add_argument("--dry-run-steps", type=int, default=0, help=">0 runs N optimizer steps and exits")
    args = parser.parse_args()

    rank, local_rank, world_size = _setup_dist()
    is_main = rank == 0
    _seed_everything(args.seed + rank)

    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[SFT] Starting TopoZoom-R1 Stage-1 LoRA SFT | world_size={world_size} "
            f"seed={args.seed} lr={args.lr} grad_accum={args.grad_accum} r={args.lora_r}",
            flush=True,
        )

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        min_pixels=256 * 28 * 28,
        max_pixels=1280 * 28 * 28,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    # Restrict LoRA strictly to LLM transformer blocks (keeps pretrained vision encoder frozen)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=r"model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
    )
    model = get_peft_model(model, lora_cfg)
    model.to(local_rank)

    if is_main:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_p = sum(p.numel() for p in model.parameters())
        print(
            f"[SFT] Trainable params: {trainable / 1e6:.2f}M / {total_p / 1e6:.1f}M "
            f"({100.0 * trainable / total_p:.2f}%)",
            flush=True,
        )

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    train_ds = TopoZoomSFTDataset(args.train_jsonl, max_samples=args.max_samples)

    # Runtime zero-overlap assertion against the disjoint calibration split
    if args.val_jsonl and Path(args.val_jsonl).exists():
        val_stems = {
            Path(im).stem
            for ln in Path(args.val_jsonl).open("r", encoding="utf-8")
            if ln.strip()
            for im in (json.loads(ln).get("images") or [])
        }
        geo_idx_stems: Dict[int, List[str]] = {}
        geo_idx_path = (
            Path(args.geollava_index_json)
            if args.geollava_index_json
            else Path(os.environ.get("GEOLLAVA_ROOT", "datasets/GeoLLaVA-Data"))
            / "geollava_raw_format"
            / "ft3_whole_shuffle.json"
        )
        if geo_idx_path.exists() and any(row.get("geo_idx") is not None for row in train_ds.rows):
            raw_meta = json.loads(geo_idx_path.read_text(encoding="utf-8"))
            for idx_i, rec_i in enumerate(raw_meta):
                rim = rec_i.get("image") or rec_i.get("images") or []
                rim_list = rim if isinstance(rim, list) else [rim]
                geo_idx_stems[idx_i] = [Path(str(x)).stem for x in rim_list]
        train_stems = set()
        for row in train_ds.rows:
            for im in (row.get("images") or []):
                train_stems.add(Path(str(im)).stem)
            for im in (row.get("orig_images") or []):
                train_stems.add(Path(str(im)).stem)
            gi = row.get("geo_idx")
            if gi is not None and int(gi) in geo_idx_stems:
                train_stems.update(geo_idx_stems[int(gi)])
        overlap = val_stems & train_stems
        assert not overlap, (
            f"Calibration overlap detected: {len(overlap)} calibration stems found in {args.train_jsonl}"
        )
        if is_main:
            print(
                f"[SFT] Verified zero calibration stem overlap (0/{len(val_stems)} stems, "
                f"source_resolved={bool(geo_idx_stems)}).",
                flush=True,
            )

    sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
        if world_size > 1
        else None
    )
    collator = TopoZoomCollator(processor, max_seq_len=args.max_seq_len)
    loader = DataLoader(
        train_ds,
        batch_size=1,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=4,
        pin_memory=True,
        collate_fn=collator,
    )

    steps_per_epoch = max(1, math.ceil(len(loader) / args.grad_accum))
    total_steps = args.dry_run_steps if args.dry_run_steps > 0 else steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
        fused=True,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    if is_main:
        print(
            f"[SFT] Dataset={len(train_ds)} | steps/epoch={steps_per_epoch} | "
            f"total_opt_steps={total_steps} | eff_batch={args.grad_accum * world_size}",
            flush=True,
        )

    global_step = 0
    running_loss = 0.0
    running_count = 0
    t0 = time.time()
    history: List[Dict[str, Any]] = []

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        for micro_i, batch in enumerate(loader):
            n_sup = batch.pop("_n_supervised_tokens")
            if n_sup == 0:
                raise RuntimeError(f"Zero supervised assistant tokens at micro_i={micro_i}; check chat template.")
            batch = {
                k: v.to(local_rank, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            is_sync = ((micro_i + 1) % args.grad_accum == 0) or (micro_i + 1 == len(loader))
            ctx = model.no_sync() if (world_size > 1 and not is_sync) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(**batch)
                    loss = out.loss / float(args.grad_accum)
                loss.backward()

            running_loss += float(loss.detach().item()) * args.grad_accum
            running_count += 1

            if is_sync:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if is_main and (global_step % args.log_every == 0 or global_step == 1 or global_step == total_steps):
                    avg_l = running_loss / max(1, running_count)
                    peak_mem = torch.cuda.max_memory_allocated(local_rank) / (1024**3)
                    cur_lr = scheduler.get_last_lr()[0]
                    elapsed_m = (time.time() - t0) / 60.0
                    eta_m = elapsed_m * (total_steps - global_step) / max(1, global_step)
                    rec = {
                        "step": global_step,
                        "total_steps": total_steps,
                        "epoch": round(epoch + (micro_i + 1) / len(loader), 3),
                        "loss": round(avg_l, 4),
                        "grad_norm": round(grad_norm, 3),
                        "lr": cur_lr,
                        "peak_vram_gib": round(peak_mem, 2),
                        "elapsed_min": round(elapsed_m, 2),
                        "eta_min": round(eta_m, 2),
                    }
                    history.append(rec)
                    print(
                        f"[SFT step {global_step}/{total_steps}] ep={rec['epoch']:.2f} "
                        f"loss={rec['loss']:.4f} gnorm={rec['grad_norm']:.2f} lr={cur_lr:.2e} "
                        f"vram={rec['peak_vram_gib']:.1f}G ETA={eta_m:.1f}m",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_count = 0
                    (out_dir / "train_metrics.json").write_text(
                        json.dumps({"history": history}, indent=2), encoding="utf-8"
                    )

                if is_main and args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                    ckpt = out_dir / f"checkpoint-step{global_step}"
                    raw_m = model.module if hasattr(model, "module") else model
                    raw_m.save_pretrained(ckpt)
                    processor.save_pretrained(ckpt)
                    print(f"[SFT] Saved intermediate LoRA checkpoint -> {ckpt}", flush=True)

                if args.dry_run_steps > 0 and global_step >= args.dry_run_steps:
                    break
        if args.dry_run_steps > 0 and global_step >= args.dry_run_steps:
            break

    if world_size > 1:
        dist.barrier()

    if is_main:
        final_lora = out_dir / "lora_final"
        raw_m = model.module if hasattr(model, "module") else model
        raw_m.save_pretrained(final_lora)
        processor.save_pretrained(final_lora)
        print(f"[SFT] Saved final LoRA adapter -> {final_lora}", flush=True)

        if args.merge_output_dir and args.dry_run_steps == 0:
            merge_p = Path(args.merge_output_dir)
            merge_p.mkdir(parents=True, exist_ok=True)
            print(f"[SFT] Merging LoRA weights into standalone bf16 model -> {merge_p}...", flush=True)
            merged = raw_m.merge_and_unload()
            merged.save_pretrained(merge_p, safe_serialization=True)
            processor.save_pretrained(merge_p)
            print(f"[SFT] Merged checkpoint ready for inference -> {merge_p}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
