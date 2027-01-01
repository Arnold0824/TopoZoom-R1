"""TopoCanvas: Coordinate-indexed topology grid and lossless multi-region active zooming.

Supports:
1. Global thumbnail rendering with optional [0..1000]x[0..1000] topology grid and quadrant anchors.
2. Three remote-sensing lossless zooming primitives (always cropped from full-resolution imagery):
   - zoom_multi: parallel multi-region lossless cropping (1-4 boxes, single or multi-image/bitemporal)
   - zoom_deep: second-order lossless drill-down inside a previously zoomed region
   - scan_grid: overlapping local/global grid scanning for dense counting and scene-wide inspection
3. Pixel-matched counterfactual low-resolution blur generation (identical pixel dimensions and header,
   zero high-frequency sensor gain) for Counterfactual Evidence Gain (CEG) evaluation.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from PIL import Image, ImageDraw, ImageFont

# Ultra-high-resolution remote sensing imagery (up to ~300 MP)
Image.MAX_IMAGE_PIXELS = None

NORM_MAX = 1000
REGION_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (0, 210, 255),    # R1: Cyan (distinct from red markers in RS imagery)
    (255, 214, 10),   # R2: Yellow
    (52, 199, 89),    # R3: Green
    (191, 90, 242),   # R4: Purple
    (255, 149, 0),    # R5: Orange
    (255, 59, 48),    # R6: Red (fallback)
)

QUADRANT_BOXES: Dict[str, Tuple[int, int, int, int]] = {
    "full": (0, 0, 1000, 1000),
    "nw": (0, 0, 500, 500),
    "ne": (500, 0, 1000, 500),
    "sw": (0, 500, 500, 1000),
    "se": (500, 500, 1000, 1000),
    "top_left": (0, 0, 500, 500),
    "top_right": (500, 0, 1000, 500),
    "bottom_left": (0, 500, 500, 1000),
    "bottom_right": (500, 500, 1000, 1000),
    "center": (250, 250, 750, 750),
}


def _load_font(size: int) -> ImageFont.ImageFont:
    """Load a crisp TrueType font if available, falling back to default bitmap font."""
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def ensure_rgb(image: Image.Image) -> Image.Image:
    """Convert any PIL image (RGBA, L, I;16, P, etc.) safely to 8-bit RGB."""
    if image.mode == "RGB":
        return image
    return image.convert("RGB")


def clamp_and_validate_box(
    box: Sequence[Union[int, float]],
    min_norm_span: int = 20,
) -> Tuple[int, int, int, int]:
    """Sanitize a [x1, y1, x2, y2] normalized box into integer [0..1000] coordinates.

    Handles inverted coordinates, out-of-range numbers, floats in [0, 1] (auto-scaled
    only when max <= 1.0 and span > 0), and enforces a minimum normalized span so
    zero-area crops never occur.
    """
    if len(box) != 4:
        raise ValueError(f"Expected 4-element bbox, got {len(box)}: {box}")

    vals = [float(v) for v in box]
    if any(math.isnan(v) or math.isinf(v) for v in vals):
        raise ValueError(f"Non-finite coordinate in bbox: {box}")

    # Auto-detect [0, 1] float format vs [0, 1000] format
    if max(abs(v) for v in vals) <= 1.0 and (vals[2] != vals[0] or vals[3] != vals[1]):
        vals = [v * NORM_MAX for v in vals]

    x1, y1, x2, y2 = vals
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1

    x1 = max(0.0, min(float(NORM_MAX), x1))
    x2 = max(0.0, min(float(NORM_MAX), x2))
    y1 = max(0.0, min(float(NORM_MAX), y1))
    y2 = max(0.0, min(float(NORM_MAX), y2))

    # Enforce minimum span while remaining inside [0, NORM_MAX]
    min_span = max(2, min(int(min_norm_span), NORM_MAX))
    if (x2 - x1) < min_span:
        cx = 0.5 * (x1 + x2)
        x1 = max(0.0, min(float(NORM_MAX - min_span), cx - 0.5 * min_span))
        x2 = x1 + min_span
    if (y2 - y1) < min_span:
        cy = 0.5 * (y1 + y2)
        y1 = max(0.0, min(float(NORM_MAX - min_span), cy - 0.5 * min_span))
        y2 = y1 + min_span

    ix1 = int(round(x1))
    iy1 = int(round(y1))
    ix2 = int(round(x2))
    iy2 = int(round(y2))

    ix1 = max(0, min(NORM_MAX - 1, ix1))
    iy1 = max(0, min(NORM_MAX - 1, iy1))
    ix2 = max(ix1 + 1, min(NORM_MAX, ix2))
    iy2 = max(iy1 + 1, min(NORM_MAX, iy2))
    return (ix1, iy1, ix2, iy2)


def norm_box_to_pixels(
    norm_box: Tuple[int, int, int, int],
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    """Map [0..1000] normalized box to exact clamped pixel coordinates on (width, height)."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    x1, y1, x2, y2 = norm_box
    px1 = int(round(x1 / float(NORM_MAX) * width))
    py1 = int(round(y1 / float(NORM_MAX) * height))
    px2 = int(round(x2 / float(NORM_MAX) * width))
    py2 = int(round(y2 / float(NORM_MAX) * height))

    px1 = max(0, min(width - 1, px1))
    py1 = max(0, min(height - 1, py1))
    px2 = max(px1 + 1, min(width, px2))
    py2 = max(py1 + 1, min(height, py2))
    return (px1, py1, px2, py2)


def compose_sub_box(
    parent_box: Tuple[int, int, int, int],
    sub_box: Sequence[Union[int, float]],
    min_norm_span: int = 10,
) -> Tuple[int, int, int, int]:
    """Compose a [0..1000] sub-box inside a parent [0..1000] box back to global [0..1000]."""
    px1, py1, px2, py2 = parent_box
    sx1, sy1, sx2, sy2 = clamp_and_validate_box(sub_box, min_norm_span=20)
    pw = px2 - px1
    ph = py2 - py1
    gx1 = px1 + (sx1 / float(NORM_MAX)) * pw
    gy1 = py1 + (sy1 / float(NORM_MAX)) * ph
    gx2 = px1 + (sx2 / float(NORM_MAX)) * pw
    gy2 = py1 + (sy2 / float(NORM_MAX)) * ph
    return clamp_and_validate_box([gx1, gy1, gx2, gy2], min_norm_span=min_norm_span)


def resize_keep_aspect(
    image: Image.Image,
    max_side: int,
    min_side: Optional[int] = None,
    min_short_side: int = 56,
) -> Image.Image:
    """Resize image preserving aspect ratio; guarantees both sides >= min_short_side (2x 28px patch)."""
    w, h = image.size
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / float(longest)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        out = image.resize((nw, nh), Image.Resampling.LANCZOS)
    elif min_side is not None and longest < min_side:
        scale = min_side / float(longest)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        out = image.resize((nw, nh), Image.Resampling.BICUBIC)
    else:
        out = image.copy()

    ow, oh = out.size
    if min(ow, oh) < min_short_side:
        nw = max(min_short_side, ow)
        nh = max(min_short_side, oh)
        out = out.resize((nw, nh), Image.Resampling.BICUBIC)
    return out


def draw_topology_grid(
    thumbnail: Image.Image,
    step: int = 200,
    draw_quadrants: bool = True,
) -> Image.Image:
    """Overlay a high-legibility semi-transparent [0..1000] geographic topology grid.

    Uses dual-contrast (dark halo plus bright line) so ticks remain visible over both dark
    water/forest and bright concrete/roofs without occluding fine targets.
    """
    base = ensure_rgb(thumbnail).convert("RGBA")
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font_size = max(12, min(18, int(min(w, h) * 0.017)))
    font = _load_font(font_size)

    ticks = list(range(step, NORM_MAX, step))
    for t in ticks:
        x = int(round(t / float(NORM_MAX) * w))
        y = int(round(t / float(NORM_MAX) * h))
        is_mid = t == 500
        halo_alpha = 125 if is_mid else 95
        line_alpha = 185 if is_mid else 145

        draw.line([(x - 1, 0), (x - 1, h)], fill=(0, 0, 0, halo_alpha), width=1)
        draw.line([(x + 1, 0), (x + 1, h)], fill=(0, 0, 0, halo_alpha), width=1)
        draw.line([(x, 0), (x, h)], fill=(255, 255, 255, line_alpha), width=1)

        draw.line([(0, y - 1), (w, y - 1)], fill=(0, 0, 0, halo_alpha), width=1)
        draw.line([(0, y + 1), (w, y + 1)], fill=(0, 0, 0, halo_alpha), width=1)
        draw.line([(0, y), (w, y)], fill=(255, 255, 255, line_alpha), width=1)

        lbl = str(t)
        bbox = draw.textbbox((0, 0), lbl, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        px = max(2, min(w - tw - 6, x - tw // 2 - 2))
        draw.rectangle([px, 2, px + tw + 4, 2 + th + 4], fill=(0, 0, 0, 175))
        draw.text((px + 2, 3), lbl, fill=(0, 255, 255, 255), font=font)

        py = max(2, min(h - th - 6, y - th // 2 - 2))
        draw.rectangle([2, py, 2 + tw + 4, py + th + 4], fill=(0, 0, 0, 175))
        draw.text((4, py + 1), lbl, fill=(0, 255, 255, 255), font=font)

    if 500 not in ticks:
        mx, my = w // 2, h // 2
        draw.line([(mx, 0), (mx, h)], fill=(255, 230, 0, 110), width=1)
        draw.line([(0, my), (w, my)], fill=(255, 230, 0, 110), width=1)

    if draw_quadrants:
        q_font = _load_font(max(11, font_size - 2))
        quad_labels = [
            ("NW (0,0)", 8, 26),
            ("NE (1000,0)", w - 92, 26),
            ("SW (0,1000)", 8, h - 22),
            ("SE (1000,1000)", w - 114, h - 22),
        ]
        for text, qx, qy in quad_labels:
            bbox = draw.textbbox((0, 0), text, font=q_font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            qx = max(4, min(w - tw - 8, qx))
            qy = max(4, min(h - th - 8, qy))
            draw.rectangle([qx - 2, qy - 1, qx + tw + 3, qy + th + 3], fill=(0, 0, 0, 155))
            draw.text((qx, qy), text, fill=(255, 235, 120, 240), font=q_font)

    return Image.alpha_composite(base, overlay).convert("RGB")


def stamp_crop_header(
    crop: Image.Image,
    label: str,
    color: Tuple[int, int, int],
    border_px: int = 3,
) -> Image.Image:
    """Attach a non-occluding header bar and thin colored frame around a crop."""
    crop = ensure_rgb(crop)
    cw, ch = crop.size
    header_h = 26
    canvas_w = cw + 2 * border_px
    canvas_h = ch + header_h + 2 * border_px

    canvas = Image.new("RGB", (canvas_w, canvas_h), color)
    canvas.paste(crop, (border_px, header_h + border_px))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas_w, header_h], fill=(18, 22, 28))
    draw.rectangle([0, 0, 10, header_h], fill=color)
    font = _load_font(14)
    draw.text((16, 5), label, fill=(255, 255, 255), font=font)
    return canvas


@dataclass
class CropRecord:
    """Metadata and rendered images for a single zoomed region."""

    region_id: str
    image_idx: int
    norm_box: Tuple[int, int, int, int]
    pixel_box: Tuple[int, int, int, int]
    raw_size: Tuple[int, int]
    out_size: Tuple[int, int]
    color: Tuple[int, int, int]
    header_text: str
    image: Image.Image
    raw_crop_no_header: Image.Image


@dataclass
class ZoomAction:
    """Parsed active-zooming action."""

    primitive: str  # "zoom_multi" | "zoom_deep" | "scan_grid" | "zoom_single"
    boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    pixel_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    image_indices: List[int] = field(default_factory=list)
    region_id: Optional[str] = None
    quadrant: Optional[str] = None
    rows: int = 2
    cols: int = 2
    with_context: bool = True
    raw_json: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ZoomObservation:
    """Output returned by TopoCanvas after executing a zooming primitive."""

    primitive: str
    records: List[CropRecord]
    minimap: Optional[Image.Image]
    summary_text: str

    def images(self, include_minimap: bool = True) -> List[Image.Image]:
        imgs = [r.image for r in self.records]
        if include_minimap and self.minimap is not None:
            imgs.append(self.minimap)
        return imgs


class TopoCanvasSession:
    """Stateful per-sample TopoCanvas engine holding full-res source images and region history."""

    def __init__(
        self,
        orig_images: Union[Image.Image, Sequence[Image.Image]],
        global_max_side: int = 980,
        crop_max_side: int = 560,
        crop_min_side: int = 336,
        minimap_max_side: int = 336,
        grid_step: int = 200,
        draw_grid: bool = True,
        stamp_headers: bool = True,
    ) -> None:
        if isinstance(orig_images, Image.Image):
            self.orig_images: List[Image.Image] = [ensure_rgb(orig_images)]
        else:
            self.orig_images = [ensure_rgb(im) for im in orig_images]
        if not self.orig_images:
            raise ValueError("TopoCanvasSession requires at least one image.")

        self.global_max_side = global_max_side
        self.crop_max_side = crop_max_side
        self.crop_min_side = crop_min_side
        self.minimap_max_side = minimap_max_side
        self.grid_step = grid_step
        self.draw_grid = draw_grid
        self.stamp_headers = stamp_headers

        # Precompute clean low-res global thumbnails (used for Round-0 and counterfactual blur)
        self.global_thumbnails_clean: List[Image.Image] = [
            resize_keep_aspect(im, max_side=global_max_side) for im in self.orig_images
        ]
        self.global_canvases: List[Image.Image] = [
            draw_topology_grid(thumb, step=grid_step) if draw_grid else thumb.copy()
            for thumb in self.global_thumbnails_clean
        ]

        self.region_registry: Dict[str, CropRecord] = {}
        self._region_counter: int = 0

    @property
    def num_images(self) -> int:
        return len(self.orig_images)

    @property
    def orig_sizes(self) -> List[Tuple[int, int]]:
        return [im.size for im in self.orig_images]

    def _next_region_id(self, prefix: str = "R") -> str:
        self._region_counter += 1
        return f"{prefix}{self._region_counter}"

    def _crop_one(
        self,
        norm_box: Tuple[int, int, int, int],
        image_idx: int,
        prefix: str = "R",
        color_idx: Optional[int] = None,
        min_norm_span: int = 20,
    ) -> CropRecord:
        idx = max(0, min(self.num_images - 1, int(image_idx)))
        norm_box = clamp_and_validate_box(norm_box, min_norm_span=min_norm_span)
        orig = self.orig_images[idx]
        ow, oh = orig.size
        px_box = norm_box_to_pixels(norm_box, ow, oh)
        raw_crop = orig.crop(px_box)
        raw_w, raw_h = raw_crop.size
        resized = resize_keep_aspect(
            raw_crop,
            max_side=self.crop_max_side,
            min_side=self.crop_min_side,
        )

        rid = self._next_region_id(prefix=prefix)
        c_idx = (self._region_counter - 1) if color_idx is None else color_idx
        color = REGION_COLORS[c_idx % len(REGION_COLORS)]
        img_tag = f"T{idx + 1} " if self.num_images > 1 else ""
        header = (
            f"[{rid} {img_tag}({norm_box[0]},{norm_box[1]})-({norm_box[2]},{norm_box[3]})"
            f" | {raw_w}x{raw_h}px]"
        )
        rendered = (
            stamp_crop_header(resized, header, color=color)
            if self.stamp_headers
            else resized
        )
        rec = CropRecord(
            region_id=rid,
            image_idx=idx,
            norm_box=norm_box,
            pixel_box=px_box,
            raw_size=(raw_w, raw_h),
            out_size=resized.size,
            color=color,
            header_text=header,
            image=rendered,
            raw_crop_no_header=resized,
        )
        self.region_registry[rid] = rec
        return rec

    def render_minimap(self, records: Sequence[CropRecord]) -> Optional[Image.Image]:
        """Render a compact global spatial minimap highlighting all active regions."""
        if not records:
            return None
        base_idx = records[0].image_idx
        mini = resize_keep_aspect(
            self.global_thumbnails_clean[base_idx],
            max_side=self.minimap_max_side,
        ).convert("RGB")
        mw, mh = mini.size
        draw = ImageDraw.Draw(mini)
        font = _load_font(12)
        for rec in records:
            if rec.image_idx != base_idx:
                continue
            bx1, by1, bx2, by2 = norm_box_to_pixels(rec.norm_box, mw, mh)
            draw.rectangle([bx1, by1, bx2, by2], outline=rec.color, width=3)
            lbl = rec.region_id
            bbox = draw.textbbox((0, 0), lbl, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            lx = max(0, min(mw - tw - 4, bx1))
            ly = max(0, min(mh - th - 4, by1))
            draw.rectangle([lx, ly, lx + tw + 4, ly + th + 2], fill=rec.color)
            draw.text((lx + 2, ly), lbl, fill=(0, 0, 0), font=font)
        return stamp_crop_header(
            mini,
            f"[Global Topology Map | {len(records)} region(s)]",
            color=(120, 140, 160),
            border_px=2,
        )

    def zoom_multi(
        self,
        boxes: Sequence[Sequence[Union[int, float]]],
        image_indices: Optional[Sequence[int]] = None,
        max_boxes: int = 4,
        include_minimap: bool = True,
        sync_bitemporal: bool = True,
    ) -> ZoomObservation:
        """Primitive 1: Parallel lossless multi-region cropping from full-resolution imagery."""
        if not boxes:
            raise ValueError("zoom_multi requires at least one box.")

        records: List[CropRecord] = []
        if self.num_images > 1 and sync_bitemporal and image_indices is None:
            paired_boxes = list(boxes)[: max(1, max_boxes // self.num_images)]
            for b_idx, box in enumerate(paired_boxes):
                nbox = clamp_and_validate_box(box)
                for img_i in range(self.num_images):
                    records.append(
                        self._crop_one(nbox, image_idx=img_i, prefix="R", color_idx=b_idx)
                    )
        else:
            limited = list(boxes)[:max_boxes]
            for i, box in enumerate(limited):
                img_i = image_indices[i] if (image_indices and i < len(image_indices)) else 0
                nbox = clamp_and_validate_box(box)
                records.append(self._crop_one(nbox, image_idx=img_i, prefix="R"))

        minimap = self.render_minimap(records) if (include_minimap and len(records) >= 2) else None
        desc = ", ".join(r.header_text for r in records)
        return ZoomObservation(
            primitive="zoom_multi",
            records=records,
            minimap=minimap,
            summary_text=f"Lossless multi-region crops retrieved from full-resolution imagery: {desc}.",
        )

    def zoom_deep(
        self,
        region_id: str,
        sub_box: Sequence[Union[int, float]],
        include_minimap: bool = True,
    ) -> ZoomObservation:
        """Primitive 2: Second-order lossless drill-down inside an earlier zoomed region."""
        key = region_id.strip().upper()
        if key not in self.region_registry:
            global_box = clamp_and_validate_box(sub_box, min_norm_span=10)
            img_idx = 0
        else:
            parent = self.region_registry[key]
            global_box = compose_sub_box(parent.norm_box, sub_box, min_norm_span=10)
            img_idx = parent.image_idx

        rec = self._crop_one(global_box, image_idx=img_idx, prefix="D", min_norm_span=10)
        minimap = self.render_minimap([rec]) if include_minimap else None
        return ZoomObservation(
            primitive="zoom_deep",
            records=[rec],
            minimap=minimap,
            summary_text=(
                f"Deep second-order lossless crop {rec.header_text} retrieved directly from "
                f"original full-resolution image (refined inside {key})."
            ),
        )

    def scan_grid(
        self,
        quadrant: Union[str, Sequence[Union[int, float]]] = "full",
        rows: int = 2,
        cols: int = 2,
        overlap: float = 0.05,
        image_idx: int = 0,
        max_tiles: int = 4,
        include_minimap: bool = True,
    ) -> ZoomObservation:
        """Primitive 3: Overlapping grid scan for dense counting and whole-scene inspection."""
        if isinstance(quadrant, str):
            q_key = quadrant.strip().lower()
            base_box = QUADRANT_BOXES.get(q_key, QUADRANT_BOXES["full"])
        else:
            base_box = clamp_and_validate_box(quadrant)

        rows = max(1, min(2, int(rows)))
        cols = max(1, min(2, int(cols)))
        while rows * cols > max_tiles:
            if cols >= rows:
                cols -= 1
            else:
                rows -= 1

        bx1, by1, bx2, by2 = base_box
        bw = bx2 - bx1
        bh = by2 - by1
        cell_w = bw / float(cols)
        cell_h = bh / float(rows)
        pad_x = cell_w * max(0.0, min(0.25, overlap))
        pad_y = cell_h * max(0.0, min(0.25, overlap))

        records: List[CropRecord] = []
        for r in range(rows):
            for c in range(cols):
                tx1 = max(bx1, bx1 + c * cell_w - pad_x)
                tx2 = min(bx2, bx1 + (c + 1) * cell_w + pad_x)
                ty1 = max(by1, by1 + r * cell_h - pad_y)
                ty2 = min(by2, by1 + (r + 1) * cell_h + pad_y)
                nbox = clamp_and_validate_box([tx1, ty1, tx2, ty2])
                records.append(self._crop_one(nbox, image_idx=image_idx, prefix="G"))

        minimap = self.render_minimap(records) if include_minimap else None
        desc = ", ".join(r.header_text for r in records)
        return ZoomObservation(
            primitive="scan_grid",
            records=records,
            minimap=minimap,
            summary_text=f"Overlapping {rows}x{cols} lossless grid scan retrieved: {desc}.",
        )

    def render_counterfactual_blur(self, record: CropRecord) -> Image.Image:
        """Generate pixel-matched counterfactual low-resolution blur counterpart for CEG.

        Crops the exact same normalized box from the low-resolution global thumbnail
        (adding zero new high-frequency sensor pixels), bilinearly upscales to the
        identical out_size, and applies the identical header and border.
        """
        thumb = self.global_thumbnails_clean[record.image_idx]
        tw, th = thumb.size
        t_px_box = norm_box_to_pixels(record.norm_box, tw, th)
        lowres_crop = thumb.crop(t_px_box)
        blurred_matched = lowres_crop.resize(record.out_size, Image.Resampling.BILINEAR)
        if self.stamp_headers:
            return stamp_crop_header(blurred_matched, record.header_text, color=record.color)
        return blurred_matched

    def _pixel_box_to_norm(
        self,
        px_box: Sequence[Union[int, float]],
        image_idx: int,
        pad_ratio: float = 0.0,
        min_pixel_span: int = 64,
    ) -> Tuple[int, int, int, int]:
        """Convert native original-image pixel coordinates [px1, py1, px2, py2] to [0..1000]."""
        idx = max(0, min(self.num_images - 1, int(image_idx)))
        ow, oh = self.orig_images[idx].size
        x1, y1, x2, y2 = [float(v) for v in px_box]
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        if pad_ratio > 0.0:
            x1 -= bw * pad_ratio
            x2 += bw * pad_ratio
            y1 -= bh * pad_ratio
            y2 += bh * pad_ratio
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        if (x2 - x1) < min_pixel_span:
            x1 = cx - 0.5 * min_pixel_span
            x2 = cx + 0.5 * min_pixel_span
        if (y2 - y1) < min_pixel_span:
            y1 = cy - 0.5 * min_pixel_span
            y2 = cy + 0.5 * min_pixel_span
        x1 = max(0.0, min(float(ow - 1), x1))
        y1 = max(0.0, min(float(oh - 1), y1))
        x2 = max(x1 + 1.0, min(float(ow), x2))
        y2 = max(y1 + 1.0, min(float(oh), y2))
        nx1 = int(round(x1 / float(ow) * NORM_MAX))
        ny1 = int(round(y1 / float(oh) * NORM_MAX))
        nx2 = int(round(x2 / float(ow) * NORM_MAX))
        ny2 = int(round(y2 / float(oh) * NORM_MAX))
        return clamp_and_validate_box([nx1, ny1, nx2, ny2], min_norm_span=4)

    def _crop_one_exact_pixels(
        self,
        px_box: Tuple[int, int, int, int],
        image_idx: int,
        prefix: str = "R",
        color_idx: Optional[int] = None,
        highlight_px_box: Optional[Tuple[int, int, int, int]] = None,
        tag_suffix: str = "",
        max_side_override: Optional[int] = None,
        min_side_override: Optional[int] = None,
    ) -> CropRecord:
        """Crop exact integer pixel bounds from original image with optional target outline."""
        idx = max(0, min(self.num_images - 1, int(image_idx)))
        orig = self.orig_images[idx]
        ow, oh = orig.size
        x1 = max(0, min(ow - 1, int(round(px_box[0]))))
        y1 = max(0, min(oh - 1, int(round(px_box[1]))))
        x2 = max(x1 + 1, min(ow, int(round(px_box[2]))))
        y2 = max(y1 + 1, min(oh, int(round(px_box[3]))))
        norm_box = clamp_and_validate_box(
            [x1 / float(ow) * NORM_MAX, y1 / float(oh) * NORM_MAX, x2 / float(ow) * NORM_MAX, y2 / float(oh) * NORM_MAX],
            min_norm_span=4,
        )
        raw_crop = orig.crop((x1, y1, x2, y2))
        raw_w, raw_h = raw_crop.size
        resized = resize_keep_aspect(
            raw_crop,
            max_side=self.crop_max_side if max_side_override is None else max_side_override,
            min_side=self.crop_min_side if min_side_override is None else min_side_override,
        )
        if highlight_px_box is not None:
            rw, rh = resized.size
            sx = rw / float(raw_w)
            sy = rh / float(raw_h)
            hx1 = max(0, min(rw - 1, int(round((highlight_px_box[0] - x1) * sx))))
            hy1 = max(0, min(rh - 1, int(round((highlight_px_box[1] - y1) * sy))))
            hx2 = max(hx1 + 1, min(rw - 1, int(round((highlight_px_box[2] - x1) * sx))))
            hy2 = max(hy1 + 1, min(rh - 1, int(round((highlight_px_box[3] - y1) * sy))))
            draw = ImageDraw.Draw(resized)
            draw.rectangle([hx1, hy1, hx2, hy2], outline=(0, 220, 255), width=2)

        rid = self._next_region_id(prefix=prefix)
        c_idx = (self._region_counter - 1) if color_idx is None else color_idx
        color = REGION_COLORS[c_idx % len(REGION_COLORS)]
        img_tag = f"T{idx + 1} " if self.num_images > 1 else ""
        header = (
            f"[{rid}{tag_suffix} {img_tag}({norm_box[0]},{norm_box[1]})-({norm_box[2]},{norm_box[3]})"
            f" | {raw_w}x{raw_h}px]"
        )
        rendered = (
            stamp_crop_header(resized, header, color=color)
            if self.stamp_headers
            else resized
        )
        rec = CropRecord(
            region_id=rid,
            image_idx=idx,
            norm_box=norm_box,
            pixel_box=(x1, y1, x2, y2),
            raw_size=(raw_w, raw_h),
            out_size=resized.size,
            color=color,
            header_text=header,
            image=rendered,
            raw_crop_no_header=resized,
        )
        self.region_registry[rid] = rec
        return rec

    def zoom_pixel_boxes(
        self,
        pixel_boxes: Sequence[Sequence[Union[int, float]]],
        image_indices: Optional[Sequence[int]] = None,
        dual_scale_context: bool = True,
        include_minimap: bool = True,
        max_boxes: int = 4,
    ) -> ZoomObservation:
        """Lossless crop from exact native pixel coordinates [px1, py1, px2, py2].

        - For 1-2 target pixel boxes with dual_scale_context=True: returns both a tight
          unaltered high-resolution crop and a 4.5x surrounding context crop.
        - For 3-4 candidate pixel boxes: returns one lossless crop per candidate with
          a thin cyan outline so all candidates fit within the single-round visual budget.
        """
        records: List[CropRecord] = []
        limited = list(pixel_boxes)[:max_boxes]
        use_dual = dual_scale_context and len(limited) <= 2
        for i, pbox in enumerate(limited):
            img_i = image_indices[i] if (image_indices and i < len(image_indices)) else 0
            idx = max(0, min(self.num_images - 1, int(img_i)))
            ow, oh = self.orig_images[idx].size
            tx1, ty1, tx2, ty2 = [float(v) for v in pbox]
            if tx1 > tx2:
                tx1, tx2 = tx2, tx1
            if ty1 > ty2:
                ty1, ty2 = ty2, ty1
            tx1 = max(0.0, min(float(ow - 1), tx1))
            ty1 = max(0.0, min(float(oh - 1), ty1))
            tx2 = max(tx1 + 1.0, min(float(ow), tx2))
            ty2 = max(ty1 + 1.0, min(float(oh), ty2))
            tw = max(1.0, tx2 - tx1)
            th = max(1.0, ty2 - ty1)
            cx, cy = 0.5 * (tx1 + tx2), 0.5 * (ty1 + ty2)
            target_int = (int(round(tx1)), int(round(ty1)), int(round(tx2)), int(round(ty2)))

            if use_dual:
                tight_w = max(tw * 1.25, 48.0)
                tight_h = max(th * 1.25, 48.0)
                tight_box = (
                    int(round(max(0.0, cx - 0.5 * tight_w))),
                    int(round(max(0.0, cy - 0.5 * tight_h))),
                    int(round(min(float(ow), cx + 0.5 * tight_w))),
                    int(round(min(float(oh), cy + 0.5 * tight_h))),
                )
                records.append(
                    self._crop_one_exact_pixels(
                        tight_box,
                        image_idx=idx,
                        prefix="R",
                        color_idx=i * 2,
                        highlight_px_box=None,
                        tag_suffix="-Tight",
                        max_side_override=560,
                        min_side_override=448,
                    )
                )
                ctx_w = max(tw * 4.5, 512.0)
                ctx_h = max(th * 4.5, 512.0)
                ctx_box = (
                    int(round(max(0.0, cx - 0.5 * ctx_w))),
                    int(round(max(0.0, cy - 0.5 * ctx_h))),
                    int(round(min(float(ow), cx + 0.5 * ctx_w))),
                    int(round(min(float(oh), cy + 0.5 * ctx_h))),
                )
                records.append(
                    self._crop_one_exact_pixels(
                        ctx_box,
                        image_idx=idx,
                        prefix="R",
                        color_idx=i * 2 + 1,
                        highlight_px_box=target_int,
                        tag_suffix="-Context",
                        max_side_override=448,
                        min_side_override=336,
                    )
                )
            else:
                cand_w = max(tw * 1.6, 128.0)
                cand_h = max(th * 1.6, 128.0)
                cand_box = (
                    int(round(max(0.0, cx - 0.5 * cand_w))),
                    int(round(max(0.0, cy - 0.5 * cand_h))),
                    int(round(min(float(ow), cx + 0.5 * cand_w))),
                    int(round(min(float(oh), cy + 0.5 * cand_h))),
                )
                records.append(
                    self._crop_one_exact_pixels(
                        cand_box,
                        image_idx=idx,
                        prefix="R",
                        color_idx=i,
                        highlight_px_box=target_int if len(limited) >= 2 else None,
                        tag_suffix=f"-Cand{i + 1}" if len(limited) >= 2 else "-Tight",
                        max_side_override=448 if len(limited) >= 3 else 560,
                        min_side_override=336 if len(limited) >= 3 else 448,
                    )
                )

        minimap = self.render_minimap(records) if (include_minimap and len(records) >= 2 and self.num_images == 1) else None
        desc = ", ".join(r.header_text for r in records)
        if use_dual:
            summary = (
                f"Exact pixel-coordinate lossless crops retrieved (R1-Tight shows pure unaltered target pixels; "
                f"R2-Context shows the 4.5x neighborhood with a thin cyan box marking the target): {desc}."
            )
        elif len(limited) >= 2:
            summary = (
                f"Parallel lossless candidate crops retrieved in order (R1..R{len(limited)} correspond 1-to-1 to the "
                f"requested candidate pixel boxes with thin cyan target outlines): {desc}."
            )
        else:
            summary = f"Exact pixel-coordinate lossless tight crop retrieved (pure unaltered target pixels): {desc}."
        return ZoomObservation(
            primitive="zoom_multi" if (dual_scale_context or len(limited) >= 2) else "zoom_single",
            records=records,
            minimap=minimap,
            summary_text=summary,
        )

    def execute_action(
        self,
        action: ZoomAction,
        include_minimap: bool = True,
        allow_multi: bool = True,
    ) -> ZoomObservation:
        """Execute a parsed ZoomAction on this TopoCanvasSession."""
        if action.pixel_boxes:
            return self.zoom_pixel_boxes(
                action.pixel_boxes,
                image_indices=action.image_indices or None,
                dual_scale_context=allow_multi and action.with_context,
                include_minimap=include_minimap and allow_multi,
                max_boxes=4 if allow_multi else 1,
            )

        prim = action.primitive
        if prim == "zoom_single" or not allow_multi:
            box = action.boxes[0] if action.boxes else (250, 250, 750, 750)
            img_idx = action.image_indices[0] if action.image_indices else 0
            return self.zoom_multi(
                [box],
                image_indices=[img_idx],
                max_boxes=1,
                include_minimap=False,
                sync_bitemporal=False,
            )
        if prim == "zoom_deep" and action.region_id and action.boxes:
            return self.zoom_deep(
                action.region_id, action.boxes[0], include_minimap=include_minimap
            )
        if prim == "scan_grid":
            return self.scan_grid(
                quadrant=action.quadrant or "full",
                rows=action.rows,
                cols=action.cols,
                image_idx=action.image_indices[0] if action.image_indices else 0,
                include_minimap=include_minimap,
            )
        boxes = action.boxes or [(250, 250, 750, 750)]
        # Anti-degeneracy guard: cropping a near-full-frame box (>=60% area) down to
        # crop_max_side loses detail relative to the overview; upgrade to a 2x2 grid scan.
        if self.num_images == 1 and len(boxes) == 1:
            bx1, by1, bx2, by2 = clamp_and_validate_box(boxes[0])
            if (bx2 - bx1) * (by2 - by1) >= 600_000:
                img_idx = action.image_indices[0] if action.image_indices else 0
                return self.scan_grid(
                    quadrant="full",
                    rows=2,
                    cols=2,
                    image_idx=img_idx,
                    include_minimap=False,
                )
        return self.zoom_multi(
            boxes,
            image_indices=action.image_indices or None,
            max_boxes=4,
            include_minimap=include_minimap,
        )


def _strip_json_comments(raw: str) -> str:
    """Strip JSONC line/block comments and trailing commas safely."""
    out = re.sub(r"/\*.*?\*/", "", raw, flags=re.DOTALL)
    out = re.sub(r"//[^\n]*", "", out)
    out = re.sub(r",\s*([}\]])", r"\1", out)
    return out


def _extract_json_objects(text: str) -> List[Dict[str, Any]]:
    """Extract candidate JSON dicts from model output (<tool_call>, fenced blocks, or braces)."""
    candidates: List[str] = []
    for m in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.DOTALL | re.IGNORECASE):
        candidates.append(m.group(1).strip())
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE):
        candidates.append(m.group(1).strip())
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    candidates.append(text[start : i + 1])
                    start = -1

    parsed: List[Dict[str, Any]] = []
    seen = set()
    for raw in candidates:
        if raw in seen:
            continue
        seen.add(raw)
        cleaned = _strip_json_comments(raw)
        for attempt in (cleaned, cleaned.replace("'", '"')):
            try:
                obj = json.loads(attempt)
                if isinstance(obj, dict):
                    parsed.append(obj)
                    break
            except json.JSONDecodeError:
                continue
    return parsed


def _parse_raw_boxes(raw: Any, clamp_norm: bool = True) -> List[Tuple[int, int, int, int]]:
    """Parse a single [x1,y1,x2,y2] or list of boxes; optionally preserve raw pixel coords."""
    if not isinstance(raw, list) or not raw:
        return []

    def _conv(b: Sequence[Any]) -> Tuple[int, int, int, int]:
        if clamp_norm:
            return clamp_and_validate_box(b)
        vals = [int(round(float(v))) for v in b]
        return (vals[0], vals[1], vals[2], vals[3])

    if len(raw) == 4 and all(isinstance(v, (int, float)) for v in raw):
        return [_conv(raw)]
    out: List[Tuple[int, int, int, int]] = []
    for item in raw:
        if isinstance(item, list) and len(item) == 4 and all(isinstance(v, (int, float)) for v in item):
            out.append(_conv(item))
        elif isinstance(item, dict) and "box" in item:
            b = item["box"]
            if isinstance(b, list) and len(b) == 4:
                out.append(_conv(b))
    return out


def _parse_boxes_field(raw: Any) -> List[Tuple[int, int, int, int]]:
    """Normalize either a single [x1,y1,x2,y2] or list of boxes into validated [0..1000] tuples."""
    return _parse_raw_boxes(raw, clamp_norm=True)


def parse_zoom_action(
    text: str,
    question_has_pixel_coords: bool = True,
) -> Tuple[Optional[ZoomAction], str]:
    """Parse a model's active-zooming tool call into a structured ZoomAction.

    Args:
        text: Raw model output string.
        question_has_pixel_coords: Whether the user question itself contains explicit
            pixel coordinates (>1000 or explicit bbox syntax). When False and the model
            places [0..1000] grid coordinates inside `pixel_boxes`, they are interpreted
            as normalized [0..1000] topology grid boxes.

    Returns:
        (action, status) where status in {"valid", "no_tool", "invalid_tool"}.
    """
    objs = _extract_json_objects(text)
    if not objs:
        m = re.search(
            r"(?:zoom_multi|zoom_single|zoom)\s*\(\s*\[*\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]*\s*\)",
            text,
            flags=re.IGNORECASE,
        )
        if not m:
            m = re.search(
                r"<zoom>\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]\s*</zoom>",
                text,
                flags=re.IGNORECASE,
            )
        if m:
            vals = [int(round(float(m.group(i)))) for i in range(1, 5)]
            if max(vals) > NORM_MAX or question_has_pixel_coords:
                return ZoomAction(primitive="zoom_multi", pixel_boxes=[tuple(vals)], raw_json={"pixel_box": vals}), "valid"  # type: ignore[list-item]
            box = clamp_and_validate_box(vals)
            return ZoomAction(primitive="zoom_single", boxes=[box], raw_json={"box": list(box)}), "valid"
        return None, "no_tool"

    for obj in objs:
        if "action" not in obj and "tool" not in obj and "name" not in obj:
            if "zoom_multi" in obj:
                obj = {"action": "zoom_multi", "boxes": obj["zoom_multi"]}
            elif "zoom_single" in obj:
                obj = {"action": "zoom_single", "box": obj["zoom_single"]}
            elif "scan_grid" in obj and isinstance(obj["scan_grid"], dict):
                obj = {"action": "scan_grid", **obj["scan_grid"]}

        name = str(obj.get("action") or obj.get("tool") or obj.get("name") or "").strip().lower()
        args = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else obj

        if name in ("answer", "final_answer", "stop", "none", "no_zoom"):
            if not any(k in args for k in ("bbox_2d", "box", "boxes", "pixel_box", "pixel_boxes")):
                return None, "no_tool"
            name = "zoom_multi"

        if name == "scan_grid":
            quadrant = args.get("quadrant", "full")
            rows = int(args.get("rows", 2))
            cols = int(args.get("cols", 2))
            img_idx = int(args.get("image_idx", 0))
            return (
                ZoomAction(
                    primitive="scan_grid",
                    quadrant=quadrant,
                    rows=rows,
                    cols=cols,
                    image_indices=[img_idx],
                    raw_json=obj,
                ),
                "valid",
            )

        if name == "zoom_deep":
            rid = str(args.get("region_id") or args.get("region") or "R1")
            boxes = _parse_boxes_field(args.get("box") or args.get("bbox") or args.get("boxes"))
            if boxes:
                return (
                    ZoomAction(
                        primitive="zoom_deep",
                        region_id=rid,
                        boxes=[boxes[0]],
                        raw_json=obj,
                    ),
                    "valid",
                )

        if name in ("zoom_multi", "zoom", "crop", "zoom_single", "zoom_in", "zoom_pixel", ""):
            raw_px = args.get("pixel_boxes") or args.get("pixel_box")
            raw_boxes = (
                args.get("boxes")
                or args.get("bboxes")
                or args.get("regions")
                or args.get("box")
                or args.get("bbox")
                or args.get("bbox_2d")
            )
            px_boxes = _parse_raw_boxes(raw_px, clamp_norm=False) if raw_px is not None else []
            norm_boxes: List[Tuple[int, int, int, int]] = []
            # Coordinate-space separation: native pixel boxes apply only when the query specifies pixel coords
            if not question_has_pixel_coords:
                if px_boxes:
                    norm_boxes = [clamp_and_validate_box(b) for b in px_boxes]
                    px_boxes = []
                if raw_boxes is not None and not norm_boxes:
                    norm_boxes = _parse_boxes_field(raw_boxes)
            else:
                if raw_boxes is not None:
                    unclamped = _parse_raw_boxes(raw_boxes, clamp_norm=False)
                    if unclamped and any(max(b) > NORM_MAX for b in unclamped):
                        px_boxes = px_boxes or unclamped
                    elif not px_boxes:
                        norm_boxes = _parse_boxes_field(raw_boxes)

            if px_boxes or norm_boxes:
                img_indices: List[int] = []
                if isinstance(args.get("image_indices"), list):
                    img_indices = [int(i) for i in args["image_indices"]]
                elif "image_idx" in args and args["image_idx"] is not None:
                    n_b = len(px_boxes) if px_boxes else len(norm_boxes)
                    img_indices = [int(args["image_idx"])] * n_b
                n_total = len(px_boxes) if px_boxes else len(norm_boxes)
                prim = "zoom_single" if (name in ("zoom", "zoom_single", "crop") and n_total == 1) else "zoom_multi"
                return (
                    ZoomAction(
                        primitive=prim,
                        boxes=norm_boxes[:4],
                        pixel_boxes=px_boxes[:4],
                        image_indices=img_indices,
                        with_context=bool(args.get("with_context", True)),
                        raw_json=obj,
                    ),
                    "valid",
                )

    return None, "invalid_tool"
