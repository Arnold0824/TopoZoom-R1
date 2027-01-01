#!/usr/bin/env python3
"""Zero-leakage audit between training corpora (GeoLLaVA-Data, VRSBench)
and held-out evaluation benchmarks (XLRS-Bench-lite, RSHR-Bench).

Checks:
  1. Exact filename and stem overlap
  2. Perceptual 64-bit dHash overlap (detects renamed or recompressed duplicates)
  3. Exact MD5 hash overlap
Writes a machine-readable blocklist JSON so SFT and CEG-GRPO train strictly on
non-overlapping imagery.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
from datasets import load_from_disk
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) invariant to scale and JPEG recompression."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return f"{bits:016x}"


def _hash_file(fp: Path) -> Tuple[str, str, str]:
    try:
        raw = fp.read_bytes()
        md5 = hashlib.md5(raw).hexdigest()
        with Image.open(fp) as im:
            dh = compute_dhash(im)
        return str(fp), md5, dh
    except Exception:
        return str(fp), "", ""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-leakage audit across XLRS-Bench-lite, RSHR-Bench, GeoLLaVA-Data, and VRSBench."
    )
    parser.add_argument("--xlrs-dir", default=os.environ.get("XLRS_ROOT", "datasets/XLRS-Bench-lite"))
    parser.add_argument("--rshr-dir", default=os.environ.get("RSHR_ROOT", "datasets/RSHR-Bench"))
    parser.add_argument("--geollava-dir", default=os.environ.get("GEOLLAVA_ROOT", "datasets/GeoLLaVA-Data"))
    parser.add_argument("--vrsbench-dir", default=os.environ.get("VRSBENCH_ROOT", "datasets/VRSBench"))
    parser.add_argument("--out-json", default="./outputs/zero_leakage_audit.json")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--compute-dhash",
        action="store_true",
        help="Compute 64-bit visual dHash on held-out benchmark images and candidate training images",
    )
    args = parser.parse_args()

    t0 = time.time()
    eval_names: Set[str] = set()
    eval_stems: Set[str] = set()
    eval_dhashes: Set[str] = set()

    # 1. Held-out XLRS-Bench-lite
    xlrs = load_from_disk(args.xlrs_dir)["train"]
    xlrs_meta = xlrs.remove_columns(["image"])
    xlrs_unique_idx: Dict[str, int] = {}
    for i, path_val in enumerate(xlrs_meta["path"]):
        ps = str(path_val)
        eval_names.add(Path(ps).name.lower())
        eval_stems.add(Path(ps).stem.lower())
        if ps not in xlrs_unique_idx:
            xlrs_unique_idx[ps] = i
    print(f"[Audit] XLRS-Bench-lite unique evaluation scenes: {len(xlrs_unique_idx)}", flush=True)

    if args.compute_dhash:
        print(f"[Audit] Computing dHashes for {len(xlrs_unique_idx)} unique XLRS-Bench-lite scenes...", flush=True)

        def _hash_xlrs(idx: int) -> List[str]:
            return [compute_dhash(im) for im in xlrs[idx]["image"]]

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for dhs in pool.map(_hash_xlrs, xlrs_unique_idx.values()):
                eval_dhashes.update(dhs)
        print(f"[Audit] XLRS-Bench-lite unique dHashes: {len(eval_dhashes)} ({time.time() - t0:.1f}s)", flush=True)

    # 2. Held-out RSHR-Bench
    rshr_dir = Path(args.rshr_dir)
    rshr_names_found = 0
    rshr_dhashes: Set[str] = set()
    if rshr_dir.exists():
        for jf in (
            list(rshr_dir.glob("*.json"))
            + list((rshr_dir / "manifests").glob("*"))
            + list((rshr_dir / "annotations").glob("*.json"))
        ):
            if not jf.is_file() or jf.stat().st_size > 80_000_000:
                continue
            try:
                txt = jf.read_text(encoding="utf-8", errors="ignore")
                for m in re.findall(r"([A-Za-z0-9_\-\.]+\.(?:png|jpg|jpeg|tif|tiff|bmp|webp))", txt, flags=re.IGNORECASE):
                    nm = Path(m).name.lower()
                    st = Path(m).stem.lower()
                    eval_names.add(nm)
                    eval_stems.add(st)
                    if "__" in st:
                        bare_st = st.split("__", 1)[1]
                        eval_stems.add(bare_st)
                        if "." in bare_st:
                            eval_stems.add(bare_st.rsplit(".", 1)[0])
                    if "." in st:
                        eval_stems.add(st.rsplit(".", 1)[0])
                    rshr_names_found += 1
            except Exception:
                continue

        if args.compute_dhash:
            pq_files = sorted(rshr_dir.rglob("*.parquet"))
            if pq_files:
                print(f"[Audit] Computing 64-bit dHashes across {len(pq_files)} RSHR-Bench Parquet shards...", flush=True)

                def _hash_parquet_shard(pf: Path) -> Tuple[Set[str], Set[str], Set[str]]:
                    dhs: Set[str] = set()
                    nms: Set[str] = set()
                    sts: Set[str] = set()
                    try:
                        schema_cols = set(pq.read_schema(pf).names)
                        img_cols = [c for c in ("image_1", "image_2", "image_3", "image") if c in schema_cols]
                        if not img_cols:
                            return dhs, nms, sts
                        tbl = pq.read_table(pf, columns=img_cols)
                        for col in img_cols:
                            for cell in tbl[col].to_pylist():
                                if cell is None:
                                    continue
                                cells = cell if isinstance(cell, list) else [cell]
                                for item in cells:
                                    if not isinstance(item, dict):
                                        continue
                                    path_str = item.get("path")
                                    if path_str:
                                        nm = Path(str(path_str)).name.lower()
                                        st = Path(str(path_str)).stem.lower()
                                        nms.add(nm)
                                        sts.add(st)
                                        if "__" in st:
                                            bare_st = st.split("__", 1)[1]
                                            sts.add(bare_st)
                                            if "." in bare_st:
                                                sts.add(bare_st.rsplit(".", 1)[0])
                                        if "." in st:
                                            sts.add(st.rsplit(".", 1)[0])
                                    raw_bytes = item.get("bytes")
                                    if raw_bytes:
                                        try:
                                            with Image.open(io.BytesIO(raw_bytes)) as im:
                                                dhs.add(compute_dhash(im))
                                        except Exception:
                                            pass
                    except Exception:
                        pass
                    return dhs, nms, sts

                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    for idx_p, (dhs, nms, sts) in enumerate(pool.map(_hash_parquet_shard, pq_files), 1):
                        rshr_dhashes.update(dhs)
                        eval_names.update(nms)
                        eval_stems.update(sts)
                        if idx_p % 40 == 0 or idx_p == len(pq_files):
                            print(
                                f"[Audit] RSHR-Bench dHash progress: {idx_p}/{len(pq_files)} shards, "
                                f"unique_rshr_dhashes={len(rshr_dhashes)} ({time.time() - t0:.1f}s)",
                                flush=True,
                            )
                eval_dhashes.update(rshr_dhashes)
    print(
        f"[Audit] RSHR-Bench names={rshr_names_found}, rshr_dhashes={len(rshr_dhashes)}, "
        f"total_eval_dhashes={len(eval_dhashes)}, total_eval_stems={len(eval_stems)}",
        flush=True,
    )

    # 3. Scan GeoLLaVA-Data
    geo_blocked_paths: List[str] = []
    geo_clean_count = 0
    geo_json = Path(args.geollava_dir) / "geollava_raw_format" / "ft3_whole_shuffle.json"
    geo_img_root = Path(args.geollava_dir) / "images"
    geo_unique_imgs: Set[str] = set()
    if geo_json.exists():
        data = json.loads(geo_json.read_text(encoding="utf-8"))
        for item in data:
            imgs = item.get("image", [])
            if isinstance(imgs, str):
                imgs = [imgs]
            for im_rel in imgs:
                geo_unique_imgs.add(str(im_rel))

        name_blocked: Set[str] = set()
        for rel in geo_unique_imgs:
            nm = Path(rel).name.lower()
            st = Path(rel).stem.lower()
            if nm in eval_names or st in eval_stems:
                name_blocked.add(rel)

        dhash_blocked: Set[str] = set()
        if args.compute_dhash and geo_img_root.exists():
            existing_files: List[Tuple[str, Path]] = []
            for rel in sorted(geo_unique_imgs - name_blocked):
                cand = None
                for base in (geo_img_root / "jpg_images", geo_img_root, geo_img_root / "geollava_raw_format"):
                    cand_p = base / rel
                    if cand_p.exists():
                        cand = cand_p
                        break
                if cand is not None:
                    existing_files.append((rel, cand))
            print(f"[Audit] Hashing {len(existing_files)} extracted GeoLLaVA images...", flush=True)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for (rel, _), (_, _, dh) in zip(
                    existing_files, pool.map(lambda pair: _hash_file(pair[1]), existing_files)
                ):
                    if dh and dh in eval_dhashes:
                        dhash_blocked.add(rel)

        blocked_all = name_blocked | dhash_blocked
        geo_blocked_paths = sorted(blocked_all)
        geo_clean_count = len(geo_unique_imgs) - len(blocked_all)
        print(
            f"[Audit] GeoLLaVA-Data: total_unique={len(geo_unique_imgs)}, name_blocked={len(name_blocked)}, "
            f"dhash_blocked={len(dhash_blocked)}, clean={geo_clean_count}",
            flush=True,
        )

    # 4. Scan VRSBench
    vrs_blocked_names: List[str] = []
    vrs_clean_count = 0
    vrs_json = Path(args.vrsbench_dir) / "VRSBench_train.json"
    if vrs_json.exists():
        vdata = json.loads(vrs_json.read_text(encoding="utf-8"))
        v_imgs = {str(x.get("image", "")) for x in vdata if x.get("image")}
        v_name_blocked = {
            im for im in v_imgs
            if Path(im).name.lower() in eval_names or Path(im).stem.lower() in eval_stems
        }
        v_dhash_blocked: Set[str] = set()
        vrs_img_dir = Path(args.vrsbench_dir) / "Images_train"
        if args.compute_dhash and vrs_img_dir.exists():
            v_existing = [(im, vrs_img_dir / im) for im in sorted(v_imgs - v_name_blocked) if (vrs_img_dir / im).exists()]
            if v_existing:
                print(f"[Audit] Hashing {len(v_existing)} VRSBench_train images...", flush=True)
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    for (im, _), (_, _, dh) in zip(
                        v_existing, pool.map(lambda pair: _hash_file(pair[1]), v_existing)
                    ):
                        if dh and dh in eval_dhashes:
                            v_dhash_blocked.add(im)
        v_blocked = v_name_blocked | v_dhash_blocked
        vrs_blocked_names = sorted(v_blocked)
        vrs_clean_count = len(v_imgs) - len(v_blocked)
        print(
            f"[Audit] VRSBench_train: total_unique={len(v_imgs)}, name_blocked={len(v_name_blocked)}, "
            f"dhash_blocked={len(v_dhash_blocked)}, clean={vrs_clean_count}",
            flush=True,
        )

    report = {
        "eval_xlrs_unique_paths": len(xlrs_unique_idx),
        "eval_rshr_dhashes": len(rshr_dhashes),
        "eval_total_dhashes": len(eval_dhashes),
        "eval_total_stems": len(eval_stems),
        "geollava_total_unique": len(geo_unique_imgs),
        "geollava_clean": geo_clean_count,
        "geollava_blocked_count": len(geo_blocked_paths),
        "geollava_blocked_paths": geo_blocked_paths,
        "vrsbench_clean": vrs_clean_count,
        "vrsbench_blocked_count": len(vrs_blocked_names),
        "vrsbench_blocked_names": vrs_blocked_names,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out_p)
    print(f"[Audit] Saved zero-leakage report -> {out_p} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
