"""Official XLRS-Bench-lite evaluation protocol (aligned with lmms-eval mcq_utils.py).

Implements:
- Official prompt construction (single-choice vs multi-choice Overall Land Use Classification)
- Official answer extraction and reasoning-safe <answer>...</answer> extraction
- Official 13 L-3 subtask scoring, 5 L-2 category aggregation, macro average (primary
  XLRS-Bench-lite metric), and micro average
- Deterministic stratified sampling helper for balanced subset evaluation
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

TASK_PAIRS: Tuple[str, ...] = (
    "Complex reasoning/Anomaly Detection and Interpretation",
    "Complex reasoning/Environmental condition reasoning",
    "Complex reasoning/Route planning",
    "Counting/Counting with changing detection",
    "Counting/Counting with complex reasoning",
    "Counting/Overall counting",
    "Counting/Regional counting",
    "Land use classification/Overall Land use classification",
    "Land use classification/Regional Land use classification",
    "Object properties/Object classification",
    "Object properties/Object color",
    "Object properties/Object motion state",
    "Object spatial relationship/Object spatial relationship",
)

SUBTASK_SHORT_NAMES: Dict[str, str] = {
    "Counting/Overall counting": "OC",
    "Counting/Regional counting": "RC",
    "Land use classification/Overall Land use classification": "OLUC",
    "Land use classification/Regional Land use classification": "RLUC",
    "Object properties/Object color": "OCC",
    "Object properties/Object classification": "OCL",
    "Object properties/Object motion state": "OMS",
    "Object spatial relationship/Object spatial relationship": "OSR",
    "Complex reasoning/Anomaly Detection and Interpretation": "AD",
    "Complex reasoning/Environmental condition reasoning": "ECR",
    "Complex reasoning/Route planning": "RP",
    "Counting/Counting with changing detection": "RCCD",
    "Counting/Counting with complex reasoning": "CCR",
}

MULTI_OPTION_TASK = "Land use classification/Overall Land use classification"

# Fine-grained, counting, and spatial subtasks benefitting directly from full-resolution crops
FINE_GRAINED_SUBTASKS = {
    "Counting/Overall counting",
    "Counting/Regional counting",
    "Counting/Counting with changing detection",
    "Counting/Counting with complex reasoning",
    "Object properties/Object color",
    "Object properties/Object classification",
    "Object properties/Object motion state",
    "Object spatial relationship/Object spatial relationship",
    "Complex reasoning/Route planning",
}

# Published official XLRS-Bench-lite reference anchors
OFFICIAL_XLRS_LITE_ANCHORS: Dict[str, Dict[str, float]] = {
    "Qwen2.5-VL-7B (Official)": {
        "OC": 33.3, "RC": 40.0, "OLUC": 31.0, "RLUC": 77.0,
        "OCC": 40.6, "OCL": 40.5, "OMS": 66.7, "OSR": 36.2,
        "AD": 68.0, "ECR": 72.0, "RP": 27.0, "RCCD": 38.3, "CCR": 45.0,
        "macro_avg": 47.4,
    },
    "Qwen2.5-VL-72B (Official)": {
        "OC": 33.3, "RC": 47.0, "OLUC": 39.0, "RLUC": 80.0,
        "OCC": 45.3, "OCL": 42.1, "OMS": 65.0, "OSR": 34.0,
        "AD": 71.0, "ECR": 74.0, "RP": 37.0, "RCCD": 43.3, "CCR": 42.0,
        "macro_avg": 50.2,
    },
}


def is_multi_option_task(category: str) -> bool:
    return category == MULTI_OPTION_TASK


def format_official_bare_prompt(doc: Mapping[str, Any]) -> str:
    """Faithful reproduction of lmms-eval xlrs_doc_to_text."""
    question = str(doc["question"])
    options = doc["multi-choice options"]
    option_prompt = "The choices are listed below:\n" + "\n".join(options) + "\n"
    cat = str(doc["category"])
    if cat not in TASK_PAIRS:
        raise ValueError(f"Unknown XLRS-Bench category: {cat}")
    if is_multi_option_task(cat):
        post_prompt = (
            "\nSelect the best answer(s) for the multiple-choice question based on the image. "
            "There may be more than one correct option. Only respond with the letter(s) "
            "corresponding to the correct answer(s) (A, B, C, D), with multiple choices "
            "separated by spaces.The answer(s) is(are):"
        )
    else:
        post_prompt = (
            "\nSelect the best answer for the multiple-choice question based on the image. "
            "Only respond with the letter corresponding to the correct answer (A, B, C, D).\n"
            "The answer is:"
        )
    return question + option_prompt + post_prompt


def extract_characters_official(s: Any) -> str:
    """Replica of lmms-eval mcq_utils.extract_characters_regex for short bare outputs."""
    if isinstance(s, dict) or s is None:
        return ""
    s = str(s).strip()
    answer_prefixes = [
        "The best answer is",
        "The correct answer is",
        "The answer is",
        "The answer",
        "The best option isThe correct option is",
        "Best answer:Best option:",
    ]
    for answer_prefix in answer_prefixes:
        s = s.replace(answer_prefix, "")

    if not re.search("[ABCDE]", s):
        return ""
    matches = re.findall(r"\(([a-eA-E])\)", s)
    if len(matches) == 0:
        matches = re.findall(r"(?:^|\s)?([a-eA-E])(?:$|[\s,.])?", s)
    if len(matches) == 0:
        matches = re.findall(r"[a-eA-E]", s)
    if len(matches) == 0:
        return ""
    return "".join(sorted({mat.upper() for mat in matches}))


def extract_answer_from_response(
    response: str,
    multi_option: bool = False,
    official_bare: bool = False,
) -> str:
    """Extract canonical sorted uppercase answer letters (e.g., 'B' or 'ACD').

    For bare baselines (official_bare=True), uses the exact lmms-eval regex.
    For structured reasoning responses, isolates <answer>...</answer> or
    'Final Answer:' first so prose letters never corrupt the parsed choice.
    """
    if not response:
        return ""
    text = str(response).strip()
    if official_bare:
        return extract_characters_official(text)

    # 1. Explicit <answer>...</answer> tag (take the last one if self-corrected)
    tag_matches = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if tag_matches:
        span = tag_matches[-1].strip()
        letters = _extract_choice_letters_strict(span, multi_option=multi_option)
        if letters:
            return letters

    # 2. Explicit "Final Answer:" / "The answer is:" / "Answer:" markers
    marker_matches = list(
        re.finditer(
            r"(?:final\s+answer(?:\(s\))?|the\s+(?:best|correct)?\s*answer(?:\(s\))?\s*(?:is|are|is\(are\))?|answer(?:\(s\))?)\s*[:\-]?\s*([^\n.;]+)",
            text,
            flags=re.IGNORECASE,
        )
    )
    if marker_matches:
        span = marker_matches[-1].group(1).strip()
        letters = _extract_choice_letters_strict(span, multi_option=multi_option)
        if letters:
            return letters

    # 3. Last non-empty line fallback (strict standalone choice letters only)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        letters = _extract_choice_letters_strict(lines[-1], multi_option=multi_option)
        if letters:
            return letters

    if len(text) <= 24:
        return extract_characters_official(text)
    return ""


def _extract_choice_letters_strict(span: str, multi_option: bool) -> str:
    """Extract standalone choice letters A-E from a concise answer span."""
    if not span:
        return ""
    s = span.strip()
    if multi_option:
        compact = re.sub(r"[\s,;/&\(\)\[\]\.\-]+", "", s)
        if compact and re.fullmatch(r"[A-Ea-e]{1,5}", compact):
            return "".join(sorted(set(compact.upper())))
    paren = re.findall(r"\(\s*([A-Ea-e])\s*\)", s)
    if paren:
        chosen = [c.upper() for c in paren]
    else:
        tokens = re.findall(r"\b([A-E])\b", s)
        if not tokens and len(s) <= 12:
            tokens = re.findall(r"\b([a-eA-E])\b", s)
        chosen = [c.upper() for c in tokens]
    if not chosen:
        return ""
    if not multi_option:
        return chosen[-1]
    return "".join(sorted(set(chosen)))


def normalize_gt_answer(gt: Any) -> str:
    """Normalize ground-truth answer string to sorted unique uppercase option letters."""
    letters = re.findall(r"[A-Ea-e]", str(gt))
    return "".join(sorted({c.upper() for c in letters}))


def score_prediction(pred_answer: str, gt_answer: str) -> int:
    """Exact-set match aligned with lmms-eval xlrs_aggregate_results."""
    p = normalize_gt_answer(pred_answer)
    g = normalize_gt_answer(gt_answer)
    if not g:
        return 0
    return 1 if set(p) == set(g) else 0


def aggregate_xlrs_results(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute official XLRS-Bench-lite metrics: 13 L-3 subtasks, L-2 groups, macro and micro avg."""
    subtask_stats: Dict[str, Dict[str, int]] = {
        tp: {"correct": 0, "total": 0} for tp in TASK_PAIRS
    }
    l2_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})

    fine_correct, fine_total = 0, 0
    macro_global_correct, macro_global_total = 0, 0
    total_correct, total_items = 0, 0

    for rec in records:
        cat = str(rec["category"])
        is_correct = int(rec.get("correct", score_prediction(rec.get("pred_answer", ""), rec.get("gt_answer", ""))))
        if cat not in subtask_stats:
            subtask_stats[cat] = {"correct": 0, "total": 0}
        subtask_stats[cat]["correct"] += is_correct
        subtask_stats[cat]["total"] += 1

        l2 = cat.split("/")[0]
        l2_stats[l2]["correct"] += is_correct
        l2_stats[l2]["total"] += 1

        total_correct += is_correct
        total_items += 1
        if cat in FINE_GRAINED_SUBTASKS:
            fine_correct += is_correct
            fine_total += 1
        else:
            macro_global_correct += is_correct
            macro_global_total += 1

    per_subtask: Dict[str, Dict[str, Any]] = {}
    macro_accs: List[float] = []
    fine_macro_accs: List[float] = []
    for tp in TASK_PAIRS:
        st = subtask_stats[tp]
        short = SUBTASK_SHORT_NAMES[tp]
        n = st["total"]
        c = st["correct"]
        acc = (100.0 * c / n) if n > 0 else 0.0
        per_subtask[short] = {
            "category": tp,
            "correct": c,
            "total": n,
            "acc": round(acc, 2),
        }
        if n > 0:
            macro_accs.append(acc)
            if tp in FINE_GRAINED_SUBTASKS:
                fine_macro_accs.append(acc)

    per_l2: Dict[str, Dict[str, Any]] = {}
    for l2, st in sorted(l2_stats.items()):
        n = st["total"]
        c = st["correct"]
        per_l2[l2] = {
            "correct": c,
            "total": n,
            "acc": round(100.0 * c / n, 2) if n > 0 else 0.0,
        }

    macro_avg = sum(macro_accs) / len(macro_accs) if macro_accs else 0.0
    micro_avg = (100.0 * total_correct / total_items) if total_items > 0 else 0.0
    fine_macro = sum(fine_macro_accs) / len(fine_macro_accs) if fine_macro_accs else 0.0
    fine_micro = (100.0 * fine_correct / fine_total) if fine_total > 0 else 0.0
    global_micro = (100.0 * macro_global_correct / macro_global_total) if macro_global_total > 0 else 0.0

    return {
        "n_samples": total_items,
        "n_subtasks_evaluated": len(macro_accs),
        "macro_avg": round(macro_avg, 2),
        "micro_avg": round(micro_avg, 2),
        "fine_grained_macro": round(fine_macro, 2),
        "fine_grained_micro": round(fine_micro, 2),
        "global_macro_tasks_micro": round(global_micro, 2),
        "per_subtask": per_subtask,
        "per_l2": per_l2,
    }


def stratified_sample_indices(
    categories: Sequence[str],
    per_subtask: int = 20,
    seed: int = 20261227,
) -> List[int]:
    """Deterministic stratified index selection across benchmark categories."""
    rng = random.Random(seed)
    by_cat: Dict[str, List[int]] = defaultdict(list)
    for idx, cat in enumerate(categories):
        by_cat[str(cat)].append(idx)

    selected: List[int] = []
    for cat in sorted(by_cat.keys()):
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        selected.extend(sorted(pool[:per_subtask]))
    return sorted(selected)
