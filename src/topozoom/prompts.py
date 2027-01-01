"""Prompt templates for single-crop zoom baselines and TopoCanvas multi-region zooming.

All templates preserve the exact benchmark question, options, and single/multi-choice
rules so comparisons remain strictly protocol-fair.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence, Tuple

from .eval_protocol import is_multi_option_task


_INLINE_CHOICE_RE = re.compile(r"^\s*\(([A-F])\)\s*(.+?)\s*$")
_INLINE_TRAIL_RE = re.compile(
    r"\s*Select the best answer(?:\(s\))? for the multiple-choice question.*",
    flags=re.IGNORECASE | re.DOTALL,
)


def split_inline_mcq(raw_question: str) -> Tuple[str, list[str]]:
    """Split inline GeoLLaVA-style MCQ text into `(clean_stem, ['(A) ...', ...])`."""
    text = str(raw_question or "").replace("<image>", "").strip()
    marker = "The choices are listed below:"
    if marker not in text:
        return text, []
    stem, rest = text.split(marker, 1)
    stem = stem.strip()
    rest = _INLINE_TRAIL_RE.sub("", rest).strip()
    options: list[str] = []
    for ln in rest.splitlines():
        m = _INLINE_CHOICE_RE.match(ln.strip())
        if m:
            options.append(f"({m.group(1).upper()}) {m.group(2).strip()}")
    if not options and rest:
        for ch, body in re.findall(r"\(([A-F])\)\s*([^\n(]+)", rest):
            options.append(f"({ch.upper()}) {body.strip()}")
    return stem, options


def _format_question_block(doc: Mapping[str, Any]) -> Tuple[str, str]:
    question = str(doc["question"])
    raw_opts = list(doc.get("multi-choice options") or [])
    if not raw_opts and "The choices are listed below:" in question:
        question, raw_opts = split_inline_mcq(question)
    options = "\n".join(raw_opts)
    multi = bool(doc.get("is_multi_option", False)) or is_multi_option_task(str(doc["category"]))
    if multi:
        answer_rule = (
            "There may be MORE THAN ONE correct option. Put ALL correct option letter(s) "
            "separated by spaces inside <answer>...</answer>, e.g., <answer>A C</answer>."
        )
    else:
        answer_rule = (
            "Select the single best option letter (A, B, C, or D) and put ONLY that letter "
            "inside <answer>...</answer>, e.g., <answer>B</answer>."
        )
    q_block = f"{question}\nThe choices are listed below:\n{options}"
    return q_block, answer_rule


_QUAD_RE = re.compile(r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]")


def extract_explicit_pixel_boxes(question: str, options: Any = None) -> list[list[int]]:
    """Extract all explicit native pixel 4-tuple boxes [x1, y1, x2, y2] in question or options."""
    text = str(question)
    if options:
        if isinstance(options, (list, tuple)):
            text += "\n" + "\n".join(str(x) for x in options)
        elif isinstance(options, dict):
            text += "\n" + "\n".join(f"{k}: {v}" for k, v in options.items())
        else:
            text += "\n" + str(options)
    found: list[list[int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for m in _QUAD_RE.finditer(text):
        vals = [int(m.group(i)) for i in range(1, 5)]
        key = (vals[0], vals[1], vals[2], vals[3])
        if key not in seen:
            seen.add(key)
            found.append(vals)
    return found


def question_mentions_pixel_box(question: str, options: Any = None) -> bool:
    """Detect whether the query or options specify explicit native pixel bounding box(es)."""
    if re.search(r"(?:bounding\s+)?box\s*:\s*\[", str(question), flags=re.IGNORECASE):
        return True
    boxes = extract_explicit_pixel_boxes(question, options=options)
    return bool(boxes) and (len(boxes) >= 2 or any(max(b) > 1000 for b in boxes))


def build_single_zoom_round0_prompt(
    doc: Mapping[str, Any],
    orig_sizes: Sequence[Tuple[int, int]],
) -> str:
    """Round-0 prompt for single-crop zoom ablation."""
    q_block, _ = _format_question_block(doc)
    size_str = ", ".join(f"Image {i + 1}: {w}x{h} px" for i, (w, h) in enumerate(orig_sizes))
    multi_img_note = (
        f" There are {len(orig_sizes)} temporal images (image_idx: 0 to {len(orig_sizes) - 1})."
        if len(orig_sizes) > 1
        else ""
    )
    has_px = question_mentions_pixel_box(str(doc["question"]))
    if has_px:
        tool_spec = (
            "The question specifies a native pixel Bounding box [px1, py1, px2, py2]. "
            "Pass those exact 4 integers to retrieve a lossless high-resolution crop:\n"
            '<tool_call>{"action": "zoom_single", "pixel_box": [px1, py1, px2, py2], "image_idx": 0}</tool_call>'
        )
    else:
        tool_spec = (
            "Output normalized [0, 1000] coordinates (x1, y1 = top-left; x2, y2 = bottom-right) "
            "for ONE lossless high-resolution crop:\n"
            '<tool_call>{"action": "zoom_single", "box": [x1, y1, x2, y2], "image_idx": 0}</tool_call>'
        )
    return (
        f"You are analyzing ultra-high-resolution remote sensing imagery ({size_str}). "
        f"You are currently viewing a downscaled global overview.{multi_img_note}\n"
        f"Step 1 (Zoom Selection ONLY): Do NOT answer or guess the question yet. "
        f"Output ONLY ONE <tool_call>...</tool_call> JSON selecting the most relevant region.\n\n"
        f"Question:\n{q_block}\n\n"
        f"{tool_spec}"
    )


def build_single_zoom_round1_prompt(
    doc: Mapping[str, Any],
    obs_summary: str,
) -> str:
    """Round-1 answer prompt for single-crop zoom ablation."""
    q_block, answer_rule = _format_question_block(doc)
    return (
        f"You are given: (1) the global overview image(s), followed by (2) the lossless original-resolution crop(s).\n"
        f"{obs_summary}\n\n"
        f"Question:\n{q_block}\n\n"
        f"Carefully inspect the high-resolution crop(s) together with the global overview. "
        f"State the key visual evidence in 1-2 sentences, then conclude with your final choice. {answer_rule}"
    )


def build_topocanvas_round0_prompt(
    doc: Mapping[str, Any],
    orig_sizes: Sequence[Tuple[int, int]],
    allow_direct_answer: bool = False,
    allow_scan_grid_hint: bool = True,
) -> str:
    """Round-0 prompt for TopoCanvas coordinate-indexed multi-region active zooming."""
    q_block, answer_rule = _format_question_block(doc)
    size_str = ", ".join(f"Image {i + 1}: {w}x{h} px" for i, (w, h) in enumerate(orig_sizes))
    is_multi_img = len(orig_sizes) > 1
    px_boxes = extract_explicit_pixel_boxes(str(doc["question"]), doc.get("multi-choice options"))
    has_px = question_mentions_pixel_box(str(doc["question"]), doc.get("multi-choice options"))

    if has_px and len(px_boxes) >= 2:
        img_idx_hint = (
            f' (Include `"image_indices": [0, 1, ...]` matching the 0-based image index of each box across the {len(orig_sizes)} images.)'
            if is_multi_img
            else ""
        )
        return (
            f"You are analyzing ultra-high-resolution remote sensing imagery ({size_str}). "
            f"You are currently viewing a downscaled global overview.\n"
            f"Step 1 (Parallel Candidate Zoom): Do NOT guess from the overview. "
            f"Output ONLY ONE <tool_call>...</tool_call> JSON passing ALL {min(4, len(px_boxes))} candidate pixel boxes "
            f"to retrieve side-by-side lossless high-resolution crops:{img_idx_hint}\n\n"
            f"Question:\n{q_block}\n\n"
            f'<tool_call>{{"action": "zoom_multi", "pixel_boxes": [[x1, y1, x2, y2], [x1, y1, x2, y2]], "image_indices": [0, 0]}}</tool_call>'
        )

    if has_px:
        return (
            f"You are analyzing ultra-high-resolution remote sensing imagery ({size_str}). "
            f"You are currently viewing a downscaled global overview.\n"
            f"Step 1 (Zoom Selection ONLY): Do NOT answer or guess the question yet. "
            f"Output ONLY ONE <tool_call>...</tool_call> JSON selecting the target region.\n\n"
            f"Question:\n{q_block}\n\n"
            f"The question specifies a native pixel Bounding box [px1, py1, px2, py2]. "
            f"Pass those exact 4 integers to retrieve lossless tight + context crops:\n"
            f'<tool_call>{{"action": "zoom_multi", "pixel_box": [px1, py1, px2, py2], "image_idx": 0}}</tool_call>'
        )

    bitemp_note = (
        f"\n- MULTI-IMAGE INPUT ({len(orig_sizes)} images: 0-based indices 0..{len(orig_sizes)-1}): "
        "Call `zoom_multi` with 1-2 [0..1000] boxes covering the target area; TopoCanvas automatically returns "
        "synchronized lossless crops across the temporal images at those exact coordinates for direct comparison."
        if is_multi_img
        else ""
    )
    # Use current-turn question only for routing when multi-turn history is prepended
    q_lower = str(doc.get("routing_question", doc["question"])).lower()
    is_multi_opt = bool(doc.get("is_multi_option", False)) or is_multi_option_task(str(doc.get("category", "")))
    is_route_plan = (
        ("route" in q_lower)
        or ("shortest driving" in q_lower)
        or ("way to get" in q_lower)
        or ("driving direction" in q_lower)
    )
    is_whole_scene_scan = allow_scan_grid_hint and (
        ("entire picture" in q_lower)
        or ("whole image" in q_lower)
        or ("types of land use" in q_lower and "red circle" not in q_lower)
        or (is_multi_opt and ("land use" in q_lower or "appear in" in q_lower or "present in" in q_lower))
        or (("how many" in q_lower or "count" in q_lower or "number of" in q_lower) and "red circle" not in q_lower and "region" not in q_lower)
        or is_route_plan
    )
    if is_whole_scene_scan:
        prim_spec = (
            "Choose the best TopoCanvas lossless primitive:\n"
            "1. Overlapping 2x2 grid scan across the full scene (strongly recommended for whole-image counting, overall multi-label land use, or full-scene route planning):\n"
            '   <tool_call>{"action": "scan_grid", "quadrant": "full", "rows": 2, "cols": 2}</tool_call>\n'
            "2. Or targeted multi-region zoom (1 to 3 boxes in [0..1000] cyan grid coordinates):\n"
            '   <tool_call>{"action": "zoom_multi", "boxes": [[x1, y1, x2, y2], [x1, y1, x2, y2]]}</tool_call>'
        )
    elif not allow_scan_grid_hint:
        prim_spec = (
            "Choose either TopoCanvas lossless primitive:\n"
            "1. Targeted multi-region zoom (1 to 3 boxes in [0..1000] cyan grid coordinates):\n"
            '   <tool_call>{"action": "zoom_multi", "boxes": [[x1, y1, x2, y2], [x1, y1, x2, y2]]}</tool_call>\n'
            "2. Overlapping 2x2 full-scene grid scan:\n"
            '   <tool_call>{"action": "scan_grid", "quadrant": "full", "rows": 2, "cols": 2}</tool_call>'
        )
    else:
        prim_spec = (
            "Locate the target object(s), red circle(s), landmarks, or route corridor using the cyan [0..1000] grid "
            "and emit ONE `zoom_multi` call with 1 to 3 targeted boxes (include a tight box around the key target "
            "and a slightly wider or second landmark box for spatial/context comparison):\n"
            '<tool_call>{"action": "zoom_multi", "boxes": [[x1, y1, x2, y2], [x1, y1, x2, y2]]}</tool_call>'
        )
    if allow_direct_answer and not is_whole_scene_scan:
        step_line = (
            f"Step 1 (Adaptive Decision): If the question asks about high-level global layout, macro scene reasoning, "
            f"future trend prediction, or is already 100% unambiguous from the overview, answer directly inside <answer>...</answer> ({answer_rule}). "
            f"Otherwise, if fine-grained pixel details, counting, small objects, or regional comparisons are needed, "
            f"output ONLY ONE <tool_call>...</tool_call> JSON.{bitemp_note}"
        )
    else:
        step_line = (
            f"Step 1 (Zoom Selection ONLY): Do NOT answer or guess the question yet. "
            f"Output ONLY ONE <tool_call>...</tool_call> JSON.{bitemp_note}"
        )
    return (
        f"You are analyzing ultra-high-resolution remote sensing imagery ({size_str}).\n"
        f"The overview has an overlaid [0..1000] x [0..1000] cyan geographic topology grid "
        f"(x: left 0 -> right 1000; y: top 0 -> bottom 1000; quadrants NW/NE/SW/SE).\n"
        f"{step_line}\n\n"
        f"Question:\n{q_block}\n\n"
        f"{prim_spec}"
    )


def build_topocanvas_round1_prompt(
    doc: Mapping[str, Any],
    obs_summary: str,
    allow_deep_zoom: bool = False,
) -> str:
    """Round-1 prompt for TopoCanvas grounded visual reasoning."""
    q_block, answer_rule = _format_question_block(doc)
    is_multi = bool(doc.get("is_multi_option", False)) or is_multi_option_task(str(doc.get("category", "")))
    multi_verify = (
        " Inspect EVERY high-resolution crop and verify EACH candidate option independently so no valid class present in any quadrant is omitted."
        if is_multi
        else ""
    )
    deep_block = (
        "\n- Only if the target was completely missed by the crop, you may emit ONE <tool_call> with `zoom_deep`."
        if allow_deep_zoom
        else ""
    )
    return (
        f"You are given: (1) the global overview image(s) with [0..1000] cyan topology grid, "
        f"followed by (2) lossless original-resolution crop(s) retrieved by TopoCanvas.\n"
        f"{obs_summary}\n"
        f"Each crop header lists its region ID and exact global [0..1000] coordinates. "
        f"(When both R1-Tight and R2-Context are provided, R1-Tight shows pure unaltered pixels of the exact target "
        f"for accurate color/category, and R2-Context shows the 4.5x surrounding area with a thin cyan box marking the target.)\n\n"
        f"Question:\n{q_block}\n"
        f"{deep_block}\n"
        f"Carefully inspect the high-resolution crop(s) together with the global topology overview.{multi_verify} "
        f"Base your decision strictly on the observed high-resolution pixels, then conclude with your final choice. {answer_rule}"
    )
