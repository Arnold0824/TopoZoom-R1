"""Zero-GPU unit tests for selective risk control, exact SGR, Marginal CRC, and entropy gating."""

from __future__ import annotations

import math

import pytest

from topozoom.calib_stop import (
    aggregate_ceg_weighted_votes,
    calibrate_conformal_abstention,
    calibrate_marginal_crc_abstention,
    calibrate_sgr_abstention,
    choice_distribution_from_logprobs,
    jitter_boxes_for_view,
    predictive_entropy,
    risk_coverage_curve,
)


def test_choice_distribution_bpe_cleaning_and_entropy() -> None:
    p_sharp = choice_distribution_from_logprobs({"\u0120A": -0.01, " B": -5.0, "c": -6.0, "D": -7.0})
    assert p_sharp["A"] > 0.98
    assert predictive_entropy(p_sharp) < 0.10

    p_unif = choice_distribution_from_logprobs({"A": -1.0, "B": -1.0, "C": -1.0, "D": -1.0})
    assert math.isclose(predictive_entropy(p_unif), math.log(4.0), rel_tol=1e-6)

    p_miss = choice_distribution_from_logprobs({"foo": -0.2})
    assert all(math.isclose(v, 0.25) for v in p_miss.values())


def test_jitter_boxes_deterministic_and_bounded() -> None:
    base = [(100, 100, 300, 300), (850, 850, 990, 990)]
    assert jitter_boxes_for_view(base, 0) == base
    view1 = jitter_boxes_for_view(base, 1)
    assert view1[0] == (75, 75, 325, 325)
    assert 0 <= view1[1][0] < view1[1][2] <= 1000
    assert 0 <= view1[1][1] < view1[1][3] <= 1000
    assert jitter_boxes_for_view(base, 4) == jitter_boxes_for_view(base, 4)


def test_aggregate_ceg_weighted_votes_favors_grounded_view() -> None:
    views = [
        {"A": 0.70, "B": 0.20, "C": 0.05, "D": 0.05},
        {"A": 0.15, "B": 0.75, "C": 0.05, "D": 0.05},
        {"A": 0.10, "B": 0.80, "C": 0.05, "D": 0.05},
    ]
    best, agg, agree = aggregate_ceg_weighted_votes(views, view_weights=[-0.5, 1.2, 1.5])
    assert best == "B"
    assert agg["B"] > 0.70
    assert math.isclose(agree, 2.0 / 3.0)

    with pytest.raises(ValueError):
        aggregate_ceg_weighted_votes([])


def test_exact_sgr_and_marginal_crc_calibration() -> None:
    confs = [0.97] * 120 + [0.45] * 80
    corr = [1] * 116 + [0] * 4 + ([1, 0] * 40)

    sgr = calibrate_sgr_abstention(confs, corr, alpha_target=0.15, delta=0.05, n_grid=25)
    assert sgr.method == "sgr_clopper_pearson"
    assert sgr.n_cal == 200
    assert sgr.val_selective_acc >= 90.0
    assert sgr.ucb_risk_pct <= 15.0
    assert sgr.val_coverage >= 55.0

    # Default wrapper routes to exact SGR
    default_cal = calibrate_conformal_abstention(confs, corr, alpha_target=0.15, delta=0.05)
    assert default_cal == sgr

    # Exact Marginal CRC (Angelopoulos et al., ICLR 2024)
    crc = calibrate_marginal_crc_abstention(confs, corr, alpha_target=0.05)
    assert crc.method == "marginal_crc"
    assert crc.n_cal == 200
    assert crc.ucb_risk_pct <= 5.0
    assert crc.val_coverage >= 55.0

    curve = risk_coverage_curve(confs, corr, coverages=(1.0, 0.8, 0.6))
    assert len(curve) == 3
    assert curve[2]["selective_acc_pct"] >= curve[0]["selective_acc_pct"]
    assert math.isclose(curve[0]["selective_acc_pct"] + curve[0]["selective_risk_pct"], 100.0, abs_tol=0.05)
