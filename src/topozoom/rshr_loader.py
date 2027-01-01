"""Zero-disk-cache PyArrow loader for RSHR-Bench Parquet shards.

Reads only non-image metadata columns across shards and lazily decodes `image_1`,
`image_2`, and `image_3` directly from the target Parquet shard with a thread-safe
bounded LRU cache, avoiding hundreds of gigabytes of uncompressed Arrow cache on disk.
"""

from __future__ import annotations

import gc
import io
import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from .eval_protocol import normalize_gt_answer
from .topocanvas import ensure_rgb

Image.MAX_IMAGE_PIXELS = None

RSHR_IMG_COLS = ("image_1", "image_2", "image_3")


class PyArrowRSHRDataset:
    """Indexed RSHR-Bench dataset with zero disk caching and thread-safe shard LRU."""

    def __init__(self, data_dir: str | Path, max_cached_shards: int = 1) -> None:
        self.data_dir = Path(data_dir)
        pqs = sorted((self.data_dir / "data").glob("test-*.parquet"))
        if not pqs:
            pqs = sorted(self.data_dir.rglob("*.parquet"))
        if not pqs:
            raise FileNotFoundError(f"No RSHR-Bench Parquet shards found under {self.data_dir}")
        self.parquet_files: List[Path] = pqs
        self.max_cached_shards = max(1, int(max_cached_shards))
        self._lock = threading.Lock()
        self._shard_cache: "OrderedDict[int, Any]" = OrderedDict()

        # Index metadata without loading image bytes
        self.items_meta: List[Dict[str, Any]] = []
        self._loc: List[Tuple[int, int]] = []  # global idx -> (shard_idx, row_in_shard)

        global_idx = 0
        for s_idx, pf in enumerate(self.parquet_files):
            schema_cols = set(pq.read_schema(pf).names)
            meta_cols = [c for c in schema_cols if c not in RSHR_IMG_COLS]
            tbl = pq.read_table(pf, columns=meta_cols)
            n_rows = tbl.num_rows
            col_lists = {c: tbl[c].to_pylist() for c in meta_cols}
            for r_idx in range(n_rows):
                row = {c: col_lists[c][r_idx] for c in meta_cols}
                opts = row.get("options")
                if isinstance(opts, str):
                    try:
                        opts = json.loads(opts)
                    except Exception:
                        pass
                if not opts:
                    opts = {
                        k: row.get(f"option_{k.lower()}", "")
                        for k in ("A", "B", "C", "D")
                        if row.get(f"option_{k.lower()}")
                    }
                gt = normalize_gt_answer(row.get("answer", ""))
                turn_val = row.get("turn_id")
                turn_str = 0 if turn_val is None else turn_val
                self.items_meta.append(
                    {
                        "ds_idx": global_idx,
                        "sample_id": f"rshr_{row.get('id', global_idx)}_{turn_str}",
                        "category": str(row.get("category", "unknown")),
                        "question": str(row.get("question", "")).strip(),
                        "options": opts,
                        "gt_answer": gt,
                        "sort_key": f"{s_idx:04d}::{row.get('image_1_path', global_idx)}",
                        # RSHR-Bench is strictly single-choice across all 1,932 items; never inspect gt at inference.
                        "is_multi_option": False,
                        "shard_idx": s_idx,
                        "row_in_shard": r_idx,
                    }
                )
                self._loc.append((s_idx, r_idx))
                global_idx += 1

    def __len__(self) -> int:
        return len(self.items_meta)

    def _get_shard_table(self, s_idx: int) -> Any:
        with self._lock:
            if s_idx in self._shard_cache:
                self._shard_cache.move_to_end(s_idx)
                return self._shard_cache[s_idx]
        pf = self.parquet_files[s_idx]
        schema_cols = set(pq.read_schema(pf).names)
        img_cols = [c for c in RSHR_IMG_COLS if c in schema_cols]
        tbl = pq.read_table(pf, columns=img_cols)
        evicted = []
        with self._lock:
            self._shard_cache[s_idx] = tbl
            while len(self._shard_cache) > self.max_cached_shards:
                _, old_tbl = self._shard_cache.popitem(last=False)
                evicted.append(old_tbl)
        if evicted:
            del evicted
            gc.collect()
            pa.default_memory_pool().release_unused()
        return tbl

    def get_images(self, ds_idx: int) -> List[Image.Image]:
        s_idx, r_idx = self._loc[ds_idx]
        tbl = self._get_shard_table(s_idx)
        out: List[Image.Image] = []
        for col in RSHR_IMG_COLS:
            if col not in tbl.column_names:
                continue
            cell = tbl[col][r_idx].as_py()
            if cell is None:
                continue
            raw_bytes: Optional[bytes] = None
            if isinstance(cell, dict):
                raw_bytes = cell.get("bytes")
            elif isinstance(cell, (bytes, bytearray)):
                raw_bytes = bytes(cell)
            if raw_bytes:
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    out.append(ensure_rgb(im.copy()))
        return out

    def __getitem__(self, ds_idx: int) -> Dict[str, Any]:
        imgs = self.get_images(ds_idx)
        rec: Dict[str, Any] = dict(self.items_meta[ds_idx])
        for i, col in enumerate(RSHR_IMG_COLS):
            rec[col] = imgs[i] if i < len(imgs) else None
        return rec


def format_rshr_bare_prompt(question: str, options: Any, is_multi_option: bool = False) -> str:
    """Format canonical MCQ prompt for RSHR-Bench without XLRS-specific category assertions."""
    if isinstance(options, str):
        try:
            options = json.loads(options)
        except Exception:
            options = [options]
    if isinstance(options, dict):
        opt_lines = [f"({k}) {v}" for k, v in options.items()]
    elif isinstance(options, list):
        opt_lines = [str(o) for o in options]
    else:
        opt_lines = []
    option_prompt = "The choices are listed below:\n" + "\n".join(opt_lines) + "\n"
    if is_multi_option:
        post = (
            "\nSelect the best answer(s) for the multiple-choice question based on the image(s). "
            "There may be more than one correct option. Only respond with the letter(s) "
            "corresponding to the correct answer(s) (A, B, C, D), with multiple choices "
            "separated by spaces. The answer(s) is(are):"
        )
    else:
        post = (
            "\nSelect the best answer for the multiple-choice question based on the image(s). "
            "Only respond with the letter corresponding to the correct answer (A, B, C, D).\n"
            "The answer is:"
        )
    return f"{question}\n{option_prompt}{post}"
