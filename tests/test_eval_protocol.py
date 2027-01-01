"""Zero-GPU unit tests for XLRS-Bench-lite official evaluation protocol."""

from __future__ import annotations

from topozoom.eval_protocol import (
    MULTI_OPTION_TASK,
    TASK_PAIRS,
    aggregate_xlrs_results,
    extract_answer_from_response,
    format_official_bare_prompt,
    score_prediction,
    stratified_sample_indices,
)


def test_single_and_multi_option_extraction() -> None:
    resp = "After inspecting Area A and Building C in Region R1, the airplane color is red. <answer>B</answer>"
    assert extract_answer_from_response(resp, multi_option=False, official_bare=False) == "B"

    resp_multi = "Both commercial areas and roads appear across the full image. <answer>A C</answer>"
    assert extract_answer_from_response(resp_multi, multi_option=True, official_bare=False) == "AC"
    assert extract_answer_from_response("</think>\n<answer>BCD</answer>", multi_option=True, official_bare=False) == "BCD"
    assert extract_answer_from_response("Final answer: A, C, D", multi_option=True, official_bare=False) == "ACD"

    # Long prose without an explicit choice tag must not spuriously match letters inside English words
    assert (
        extract_answer_from_response(
            "The image shows a mix of residential areas, farmland, and industrial zones without a clear choice tag.",
            multi_option=True,
            official_bare=False,
        )
        == ""
    )

    assert score_prediction("AC", "C A") == 1
    assert score_prediction("A", "AC") == 0


def test_official_prompt_and_aggregation() -> None:
    doc = {
        "question": "What land use types appear?",
        "multi-choice options": ["(A) Forest", "(B) Water", "(C) Urban", "(D) Farmland"],
        "category": MULTI_OPTION_TASK,
    }
    prompt = format_official_bare_prompt(doc)
    assert "more than one correct option" in prompt

    recs = [
        {"category": TASK_PAIRS[0], "pred_answer": "A", "gt_answer": "A"},
        {"category": TASK_PAIRS[0], "pred_answer": "A", "gt_answer": "A"},
        {"category": TASK_PAIRS[1], "pred_answer": "B", "gt_answer": "A"},
    ]
    agg = aggregate_xlrs_results(recs)
    assert agg["macro_avg"] == 50.0
    assert agg["micro_avg"] == 66.67

    cats = [TASK_PAIRS[i % 3] for i in range(60)]
    s1 = stratified_sample_indices(cats, per_subtask=5, seed=20261227)
    s2 = stratified_sample_indices(cats, per_subtask=5, seed=20261227)
    assert s1 == s2 and len(s1) == 15
