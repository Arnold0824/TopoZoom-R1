#!/usr/bin/env python3
"""Build a balanced zero-leakage open-scene and fine-grained SFT dataset for TopoZoom-R1.

Constructs a balanced curriculum combining:
  1. Multi-option land-use scenes rendered with overlapping 2x2 `scan_grid` plus
     option-order permutation augmentation.
  2. Whole-scene route planning, counting, spatial relationship, and synchronized
     bitemporal change detection traces using TopoCanvas primitives.
  3. Adaptive Round-0 direct-answer examples for unambiguous macro scene reasoning.
  4. Fine-grained replay examples (dual-scale pixel boxes, multi-box grounding, and
     Earth-science QA) preserving fine-target accuracy alongside open-scene balance.

Enforces strict stem-level disjointness against the held-out calibration split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from topozoom.eval_protocol import normalize_gt_answer  # noqa: E402
from topozoom.prompts import build_topocanvas_round0_prompt, build_topocanvas_round1_prompt  # noqa: E402
from topozoom.topocanvas import TopoCanvasSession, ZoomAction, ensure_rgb  # noqa: E402


_CHOICE_LINE_RE = re.compile(r"^\s*\(([A-E])\)\s*(.+?)\s*$")
_TRAIL_INST_RE = re.compile(
    r"\s*Select the best answer(?:\(s\))? for the multiple-choice question.*",
    flags=re.IGNORECASE | re.DOTALL,
)


def split_geo_question_and_options(raw_question: str) -> Tuple[str, List[str]]:
    """Parse inline GeoLLaVA-style MCQ text into `(stem, ['(A) ...', ...])`."""
    text = str(raw_question or "").replace("<image>", "").strip()
    marker = "The choices are listed below:"
    if marker in text:
        stem, rest = text.split(marker, 1)
    else:
        stem, rest = text, ""
    stem = stem.strip()
    rest = _TRAIL_INST_RE.sub("", rest).strip()

    options: List[str] = []
    for ln in rest.splitlines():
        m = _CHOICE_LINE_RE.match(ln.strip())
        if m:
            options.append(f"({m.group(1).upper()}) {m.group(2).strip()}")
    if not options and rest:
        found = re.findall(r"\(([A-E])\)\s*([^\n(]+)", rest)
        for ch, body in found:
            options.append(f"({ch.upper()}) {body.strip()}")
    return stem, options


def permute_mcq_options(
    options: Sequence[str],
    gt_answer: str,
    rng: random.Random,
) -> Tuple[List[str], str]:
    """Randomly permute `(A)..(D)` choice texts and remap single/multi-option `gt_answer`."""
    parsed: List[Tuple[str, str]] = []
    for opt in options:
        m = _CHOICE_LINE_RE.match(str(opt).strip())
        if not m:
            return list(options), normalize_gt_answer(gt_answer)
        parsed.append((m.group(1).upper(), m.group(2).strip()))

    if len(parsed) < 2:
        return list(options), normalize_gt_answer(gt_answer)

    letters = [ch for ch, _ in parsed]
    old_indices = list(range(len(parsed)))
    rng.shuffle(old_indices)

    new_opts: List[str] = []
    old_to_new: Dict[str, str] = {}
    for new_pos, old_pos in enumerate(old_indices):
        old_ch, body = parsed[old_pos]
        new_ch = letters[new_pos]
        old_to_new[old_ch] = new_ch
        new_opts.append(f"({new_ch}) {body}")

    gt_norm = normalize_gt_answer(gt_answer)
    remapped = "".join(sorted(old_to_new[ch] for ch in gt_norm if ch in old_to_new))
    if not remapped:
        remapped = gt_norm
    return new_opts, remapped


def classify_open_query(row: Dict[str, Any]) -> str:
    """Classify open-scene queries into balanced curriculum buckets."""
    q = str(row.get("question", "")).lower()
    gt = normalize_gt_answer(row.get("gt_answer", ""))
    n_imgs = len(row.get("images") or [])
    bucket = str(row.get("bucket", ""))

    if n_imgs >= 2:
        return "change_det_multi"
    if len(gt) > 1 or "more than one" in q or "select all land use" in q or "select the options" in q:
        return "land_use_mo"
    if "land use" in q or "land-use" in q or "land cover" in q:
        return "land_use_single"
    if "route" in q or "shortest driving" in q or "way to get" in q or "driving direction" in q:
        return "route_planning"
    if "how many" in q or "count" in q or "number of" in q:
        return "counting"
    if (
        "spatial relationship" in q
        or "position of" in q
        or "relative to" in q
        or "located towards" in q
        or bucket == "spatial_rel"
    ):
        return "spatial_rel"
    macro_kws = (
        "anomaly", "unusual", "abnormal", "suggest", "environmental", "park", "green space",
        "why ", "predict", "future", "impact", "recommend", "suitable", "risk", "hazard",
        "disaster", "flood", "traffic", "urban", "development", "pollution", "climate",
        "infrastructure", "function", "purpose", "benefit", "challenge", "likely",
    )
    if any(kw in q for kw in macro_kws):
        return "macro_reasoning"
    return "other_open"


def _make_mm_user(num_images: int, text: str) -> Dict[str, Any]:
    content: List[Dict[str, Any]] = [{"type": "image"} for _ in range(num_images)]
    content.append({"type": "text", "text": text})
    return {"role": "user", "content": content}


def _format_gt_answer_tag(gt: str, is_multi: bool) -> str:
    g = normalize_gt_answer(gt)
    if is_multi and len(g) > 1:
        return f"<answer>{' '.join(list(g))}</answer>"
    return f"<answer>{g}</answer>"


def _scene_cache_key(img_paths: Sequence[str]) -> str:
    return hashlib.md5("|".join(str(p) for p in img_paths).encode("utf-8")).hexdigest()[:16]


def _render_scene_assets(
    img_paths: Sequence[str],
    cache_dir: Path,
    need_scan_grid: bool,
    global_max_side: int = 1024,
    crop_max_side: int = 672,
) -> Optional[Dict[str, Any]]:
    """Render and cache overview plus optional 2x2 scan_grid crops once per unique scene."""
    key = _scene_cache_key(img_paths)
    meta_path = cache_dir / f"{key}_meta.json"

    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (not need_scan_grid) or meta.get("scan_paths"):
                if all(Path(p).exists() for p in meta["overview_paths"]) and all(
                    Path(p).exists() for p in meta.get("scan_paths", [])
                ):
                    return meta
        except Exception:
            pass

    raw_imgs: List[Image.Image] = []
    try:
        for img_path in img_paths:
            with Image.open(img_path) as im:
                im.load()
                raw_imgs.append(ensure_rgb(im).copy())
    except Exception:
        return None

    sess = TopoCanvasSession(
        raw_imgs,
        global_max_side=global_max_side,
        crop_max_side=crop_max_side,
        crop_min_side=336,
        draw_grid=True,
        stamp_headers=True,
    )
    ov_paths: List[str] = []
    for i, ov in enumerate(sess.global_canvases):
        op = cache_dir / f"{key}_ov{i}.jpg"
        if not op.exists():
            ov.save(op, format="JPEG", quality=92)
        ov_paths.append(str(op))

    scan_paths: List[str] = []
    scan_summary = ""
    if need_scan_grid:
        if len(raw_imgs) >= 2:
            act = ZoomAction(
                primitive="zoom_multi",
                boxes=[(0, 0, 1000, 550), (0, 450, 1000, 1000)],
                image_indices=[0, 0],
            )
            obs = sess.execute_action(act, include_minimap=False, allow_multi=True)
        else:
            act = ZoomAction(primitive="scan_grid", quadrant="full", rows=2, cols=2, image_indices=[0])
            obs = sess.execute_action(act, include_minimap=False, allow_multi=True)
        for j, im_crop in enumerate(obs.images(include_minimap=False)):
            cp = cache_dir / f"{key}_sg{j}.jpg"
            if not cp.exists():
                im_crop.save(cp, format="JPEG", quality=92)
            scan_paths.append(str(cp))
        scan_summary = obs.summary_text

    meta = {
        "orig_sizes": [list(s) for s in sess.orig_sizes],
        "overview_paths": ov_paths,
        "scan_paths": scan_paths,
        "scan_summary": scan_summary,
        "max_side": max(max(w, h) for w, h in sess.orig_sizes),
    }
    tmp = meta_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta), encoding="utf-8")
    os.replace(tmp, meta_path)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Balanced Zero-Leakage SFT Dataset.")
    parser.add_argument("--open-pool", required=True, help="Zero-leakage open-scene pool JSONL")
    parser.add_argument("--fine-grained-sft", required=True, help="Fine-grained replay JSONL")
    parser.add_argument("--calibration-jsonl", required=True, help="Disjoint calibration JSONL to exclude")
    parser.add_argument("--out-dir", default="./outputs/balanced_sft")
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--n-rp", type=int, default=2600)
    parser.add_argument("--n-count", type=int, default=1800)
    parser.add_argument("--n-spatial", type=int, default=1800)
    parser.add_argument("--n-macro-direct", type=int, default=1400)
    parser.add_argument("--oluc-perms", type=int, default=4)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "img_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load calibration stems to enforce strict disjointness
    cal_stems = set()
    with open(args.calibration_jsonl, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            for im in r.get("images") or []:
                cal_stems.add(Path(im).stem)

    # 2. Classify open-scene training pool
    by_cls: Dict[str, List[Dict[str, Any]]] = {
        "land_use_mo": [],
        "land_use_single": [],
        "route_planning": [],
        "counting": [],
        "spatial_rel": [],
        "change_det_multi": [],
        "macro_reasoning": [],
        "other_open": [],
    }
    skipped_val = 0
    with open(args.open_pool, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            imgs = r.get("images") or []
            if not imgs:
                continue
            if any(Path(im).stem in cal_stems for im in imgs):
                skipped_val += 1
                continue
            gt = normalize_gt_answer(r.get("gt_answer", ""))
            if not gt:
                continue
            cls = classify_open_query(r)
            by_cls[cls].append(r)

    print(
        f"[BalancedSFT] Pool classified (cal_excluded={skipped_val}): "
        + ", ".join(f"{k}={len(v)}" for k, v in by_cls.items()),
        flush=True,
    )

    def _pick(rows: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        cp = list(rows)
        rng.shuffle(cp)
        return cp[: min(k, len(cp))]

    sel_lu_mo = list(by_cls["land_use_mo"])
    sel_lu_single = list(by_cls["land_use_single"])
    sel_cd = list(by_cls["change_det_multi"])
    sel_rp = _pick(by_cls["route_planning"], args.n_rp)
    sel_cnt = _pick(by_cls["counting"], args.n_count)
    sel_sp = _pick(by_cls["spatial_rel"], args.n_spatial)

    macro_pool = list(by_cls["macro_reasoning"])
    rng.shuffle(macro_pool)
    if len(macro_pool) < args.n_macro_direct:
        extra = list(by_cls["other_open"])
        rng.shuffle(extra)
        macro_pool.extend(extra[: args.n_macro_direct - len(macro_pool)])
    sel_macro = macro_pool[: args.n_macro_direct]

    # 3. Render unique scenes in parallel
    scene_needs: Dict[Tuple[str, ...], bool] = {}
    for group, need_sg in [
        (sel_lu_mo, True),
        (sel_lu_single, True),
        (sel_cd, True),
        (sel_rp, True),
        (sel_cnt, True),
        (sel_sp, True),
        (sel_macro, False),
    ]:
        for r in group:
            key = tuple(r["images"])
            scene_needs[key] = scene_needs.get(key, False) or need_sg

    print(
        f"[BalancedSFT] Rendering {len(scene_needs)} unique scenes "
        f"({sum(1 for v in scene_needs.values() if v)} with 2x2 scan_grid) across {args.workers} workers...",
        flush=True,
    )
    scene_meta: Dict[Tuple[str, ...], Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            (key, pool.submit(_render_scene_assets, key, cache_dir, need_sg))
            for key, need_sg in scene_needs.items()
        ]
        done_c = 0
        for key, fut in futs:
            res = fut.result()
            if res is not None:
                scene_meta[key] = res
            done_c += 1
            if done_c % 1000 == 0 or done_c == len(futs):
                print(f"  rendered {done_c}/{len(futs)} scenes ({(time.time() - t0) / 60:.1f}m)", flush=True)

    # 4. Build open-scene SFT records
    records: List[Dict[str, Any]] = []
    counts: Counter[str] = Counter()

    scan_call_single = '<tool_call>{"action": "scan_grid", "quadrant": "full", "rows": 2, "cols": 2}</tool_call>'
    bitemp_call = '<tool_call>{"action": "zoom_multi", "boxes": [[0, 0, 1000, 550], [0, 450, 1000, 1000]]}</tool_call>'

    def _add_scan_records(
        rows: Sequence[Dict[str, Any]],
        src_tag: str,
        is_multi_opt: bool,
        t0_ratio: float,
        n_perms: int = 1,
        is_bitemp: bool = False,
    ) -> None:
        for idx, r in enumerate(rows):
            meta = scene_meta.get(tuple(r["images"]))
            if not meta or not meta.get("scan_paths"):
                continue
            stem, opts = split_geo_question_and_options(r["question"])
            if not opts:
                continue
            gt_base = normalize_gt_answer(r["gt_answer"])
            orig_sizes = [tuple(s) for s in meta["orig_sizes"]]
            ov_paths = list(meta["overview_paths"])
            all_t1_paths = ov_paths + list(meta["scan_paths"])

            for perm_i in range(n_perms):
                if perm_i == 0:
                    cur_opts, cur_gt = list(opts), gt_base
                else:
                    cur_opts, cur_gt = permute_mcq_options(opts, gt_base, rng)
                doc = {
                    "question": stem,
                    "multi-choice options": cur_opts,
                    "category": "Land use classification/Overall Land use classification" if is_multi_opt else src_tag,
                    "is_multi_option": is_multi_opt,
                }
                round1_prompt = build_topocanvas_round1_prompt(doc, meta["scan_summary"], allow_deep_zoom=False)
                records.append(
                    {
                        "source": f"balanced_{src_tag}_t1",
                        "task": src_tag,
                        "geo_idx": r.get("geo_idx", idx),
                        "orig_images": list(r["images"]),
                        "images": all_t1_paths,
                        "messages": [
                            _make_mm_user(len(all_t1_paths), round1_prompt),
                            {"role": "assistant", "content": _format_gt_answer_tag(cur_gt, is_multi_opt)},
                        ],
                    }
                )
                counts[f"balanced_{src_tag}_t1"] += 1

                if perm_i == 0 and rng.random() < t0_ratio:
                    round0_prompt = build_topocanvas_round0_prompt(doc, orig_sizes, allow_direct_answer=True)
                    call_txt = bitemp_call if (is_bitemp and len(orig_sizes) >= 2) else scan_call_single
                    records.append(
                        {
                            "source": f"balanced_{src_tag}_t0",
                            "task": src_tag,
                            "geo_idx": r.get("geo_idx", idx),
                            "orig_images": list(r["images"]),
                            "images": ov_paths,
                            "messages": [
                                _make_mm_user(len(ov_paths), round0_prompt),
                                {"role": "assistant", "content": call_txt},
                            ],
                        }
                    )
                    counts[f"balanced_{src_tag}_t0"] += 1

    _add_scan_records(sel_lu_mo, "oluc_mo", is_multi_opt=True, t0_ratio=1.0, n_perms=args.oluc_perms)
    _add_scan_records(sel_lu_single, "land_use_single", is_multi_opt=False, t0_ratio=1.0, n_perms=1)
    _add_scan_records(sel_rp, "route_planning", is_multi_opt=False, t0_ratio=0.25, n_perms=1)
    _add_scan_records(sel_cnt, "counting", is_multi_opt=False, t0_ratio=0.25, n_perms=1)
    _add_scan_records(sel_sp, "spatial_rel", is_multi_opt=False, t0_ratio=0.25, n_perms=1)
    _add_scan_records(sel_cd, "change_det", is_multi_opt=False, t0_ratio=1.0, n_perms=2, is_bitemp=True)

    # Round-0 direct-answer records for unambiguous macro reasoning
    for idx, r in enumerate(sel_macro):
        meta = scene_meta.get(tuple(r["images"]))
        if not meta:
            continue
        stem, opts = split_geo_question_and_options(r["question"])
        if not opts:
            continue
        gt = normalize_gt_answer(r["gt_answer"])
        orig_sizes = [tuple(s) for s in meta["orig_sizes"]]
        ov_paths = list(meta["overview_paths"])
        doc = {
            "question": stem,
            "multi-choice options": opts,
            "category": "macro_reasoning",
            "is_multi_option": len(gt) > 1,
        }
        round0_prompt = build_topocanvas_round0_prompt(doc, orig_sizes, allow_direct_answer=True)
        records.append(
            {
                "source": "balanced_macro_direct",
                "task": "macro_reasoning",
                "geo_idx": r.get("geo_idx", idx),
                "orig_images": list(r["images"]),
                "images": ov_paths,
                "messages": [
                    _make_mm_user(len(ov_paths), round0_prompt),
                    {"role": "assistant", "content": _format_gt_answer_tag(gt, len(gt) > 1)},
                ],
            }
        )
        counts["balanced_macro_direct"] += 1

    # 5. Fine-grained replay pool
    replay_caps = {
        "geollava_px_t1": 3000,
        "geollava_px_t0": 800,
        "vrsbench_multibox_t1": 900,
        "vrsbench_multibox_t0": 900,
        "vrsbench_refer": 1200,
        "distill_32b_t1": 800,
        "distill_32b_t0": 600,
        "distill_32b_t0_adapt": 400,
        "distill_32b_direct": 200,
        "vrsbench_vqa_color": 300,
        "vrsbench_vqa_shape": 300,
        "vrsbench_vqa_count": 300,
        "vrsbench_vqa_position": 300,
        "earth_silver": 500,
    }
    replay_by_src: Dict[str, List[Dict[str, Any]]] = {k: [] for k in replay_caps}
    with open(args.fine_grained_sft, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            src_name = str(r.get("source", ""))
            if src_name in replay_by_src:
                orig_imgs = r.get("orig_images") or r.get("images") or []
                if any(Path(im).stem in cal_stems for im in orig_imgs):
                    continue
                replay_by_src[src_name].append(r)

    for src_name, cap in replay_caps.items():
        pool_rows = replay_by_src[src_name]
        rng.shuffle(pool_rows)
        chosen = pool_rows[:cap]
        records.extend(chosen)
        counts[f"replay_{src_name}"] += len(chosen)

    rng.shuffle(records)
    out_jsonl = out_dir / "balanced_sft_train.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "total_records": len(records),
        "val_excluded_from_pool": skipped_val,
        "source_counts": dict(sorted(counts.items())),
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "balanced_sft_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[BalancedSFT] DONE -> {out_jsonl} | total={len(records)} elapsed={(time.time() - t0) / 60:.1f}m", flush=True)
    for k, v in sorted(counts.items()):
        print(f"  {k:32s}: {v:5d}")


if __name__ == "__main__":
    main()
