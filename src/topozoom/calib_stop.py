"""Selective risk control, upfront predictive entropy, and shifted multi-view aggregation.

Implements:
1. Single-pass upfront predictive entropy H(p) computed via a prefix-cached 1-token option readout.
2. Entropy-gated multi-view shifted re-cropping and sharpness-weighted probability fusion.
3. Exact finite-sample Selective Guaranteed Risk (SGR; Geifman & El-Yaniv 2017 / Bates et al. 2021,
   Clopper-Pearson binomial upper confidence bound with Bonferroni multiplicity correction) and
   Marginal Conformal Risk Control (Angelopoulos et al., ICLR 2024) calibrated strictly on a
   disjoint calibration split with zero test-set leakage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .topocanvas import clamp_and_validate_box


def choice_distribution_from_logprobs(
    token_logprobs: Mapping[str, float],
    choices: Sequence[str] = ("A", "B", "C", "D"),
) -> Dict[str, float]:
    """Normalize raw log-probabilities over valid choice letters into a probability simplex.

    Handles BPE space markers and lightweight option wrappers returned by vLLM decoded tokens.
    """
    raw: Dict[str, float] = {}
    for ch in choices:
        best_lp = -1e9
        for tok, lp in token_logprobs.items():
            norm = tok.replace("\u0120", " ").replace("\u2581", " ").strip(" ()[]\t\n\r.:").upper()
            if norm == ch:
                best_lp = max(best_lp, float(lp))
        raw[ch] = best_lp

    max_lp = max(raw.values())
    if max_lp <= -1e8:
        u = 1.0 / max(1, len(choices))
        return {ch: u for ch in choices}

    exps = {ch: math.exp(lp - max_lp) if lp > -1e8 else 0.0 for ch, lp in raw.items()}
    z = sum(exps.values())
    if z <= 0.0:
        u = 1.0 / max(1, len(choices))
        return {ch: u for ch in choices}
    return {ch: v / z for ch, v in exps.items()}


def predictive_entropy(probs: Mapping[str, float]) -> float:
    """Shannon entropy H(p) in nats over candidate options."""
    h = 0.0
    for p in probs.values():
        if p > 1e-12:
            h -= p * math.log(p)
    return float(h)


def jitter_boxes_for_view(
    boxes: Sequence[Tuple[int, int, int, int]],
    view_idx: int,
) -> List[Tuple[int, int, int, int]]:
    """Deterministic multi-view spatial jitter (scale expansion and directional shift).

    view_idx=0: original proposed boxes (unchanged)
    view_idx=1: 1.25x symmetric context expansion
    view_idx=2..7: mild directional shifts and scale perturbations for consistency voting
    """
    if view_idx == 0:
        return [clamp_and_validate_box(b) for b in boxes]

    # Deterministic schedule of (scale_factor, dx_frac, dy_frac)
    schedule = [
        (1.00, 0.00, 0.00),
        (1.25, 0.00, 0.00),
        (1.15, -0.10, -0.10),
        (1.15, +0.10, -0.10),
        (1.15, -0.10, +0.10),
        (1.15, +0.10, +0.10),
        (1.40, 0.00, 0.00),
        (0.85, 0.00, 0.00),
    ]
    sf, dx_f, dy_f = schedule[view_idx % len(schedule)]
    out: List[Tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in boxes:
        w = max(20.0, float(x2 - x1))
        h = max(20.0, float(y2 - y1))
        cx = 0.5 * (x1 + x2) + dx_f * w
        cy = 0.5 * (y1 + y2) + dy_f * h
        nw = w * sf
        nh = h * sf
        out.append(clamp_and_validate_box([cx - 0.5 * nw, cy - 0.5 * nh, cx + 0.5 * nw, cy + 0.5 * nh]))
    return out


def aggregate_ceg_weighted_votes(
    view_probs: Sequence[Mapping[str, float]],
    view_weights: Optional[Sequence[float]] = None,
    choices: Sequence[str] = ("A", "B", "C", "D"),
) -> Tuple[str, Dict[str, float], float]:
    """Aggregate M multi-view probability distributions via sharpness-weighted linear pooling.

    Returns:
        (best_choice, aggregated_probs, agreement_score)
    """
    m = len(view_probs)
    if m == 0:
        raise ValueError("view_probs must be non-empty.")

    if view_weights is None or len(view_weights) != m:
        ws = [1.0] * m
    else:
        ws = [max(0.1, math.exp(min(3.0, max(-2.0, float(w))))) for w in view_weights]
    w_sum = sum(ws)
    norm_w = [w / w_sum for w in ws]

    agg = {ch: 0.0 for ch in choices}
    top_votes: List[str] = []
    for probs, w in zip(view_probs, norm_w):
        best_v = max(choices, key=lambda c: probs.get(c, 0.0))
        top_votes.append(best_v)
        for ch in choices:
            agg[ch] += w * probs.get(ch, 0.0)

    best_choice = max(choices, key=lambda c: agg[c])
    agreement = sum(1 for v in top_votes if v == best_choice) / float(m)
    return best_choice, agg, agreement


def _clopper_pearson_ucb(n_err: int, k: int, delta: float) -> float:
    """Exact Clopper-Pearson (1 - delta) upper confidence bound on binomial error rate p."""
    if k <= 0:
        return 1.0
    if n_err >= k:
        return 1.0
    from scipy.stats import beta as beta_dist

    return float(beta_dist.ppf(1.0 - delta, n_err + 1, k - n_err))


@dataclass
class ConformalCalibration:
    """Selective risk threshold calibrated strictly on a disjoint calibration split."""

    alpha_target: float
    threshold_score: float
    val_coverage: float
    val_selective_acc: float
    n_cal: int
    method: str = "sgr_clopper_pearson"
    delta: float = 0.05
    ucb_risk_pct: float = 0.0


def calibrate_sgr_abstention(
    val_confidences: Sequence[float],
    val_correct: Sequence[int],
    alpha_target: float = 0.15,
    delta: float = 0.05,
    n_grid: int = 25,
) -> ConformalCalibration:
    """Exact Selective Guaranteed Risk (SGR; Geifman & El-Yaniv 2017 / Bates et al. 2021).

    Searches a fixed quantile grid of `n_grid` candidate thresholds with Bonferroni multiplicity
    correction (`delta_eff = delta / n_grid`) and selects the lowest threshold whose exact
    Clopper-Pearson binomial upper confidence bound on conditional selective error is <= alpha_target:
        P(R_sel(tau_hat) <= alpha_target) >= 1 - delta   (under exchangeable calibration).
    """
    confs = np.asarray(list(val_confidences), dtype=np.float64)
    corr = np.asarray(list(val_correct), dtype=np.float64)
    n = len(confs)
    if n == 0:
        return ConformalCalibration(alpha_target, 1.01, 0.0, 0.0, 0, "sgr_clopper_pearson", delta, 100.0)

    # Fixed data-independent Bonferroni denominator m_tests = n_grid
    qs = np.linspace(0.0, 0.96, n_grid)
    grid = np.unique(np.quantile(confs, qs))
    m_tests = max(1, int(n_grid))
    delta_eff = delta / float(m_tests)

    best_tau = 1.01
    best_cov = 0.0
    best_acc = 0.0
    best_ucb = 1.0
    for tau in sorted(grid):
        mask = confs >= tau
        k = int(mask.sum())
        if k == 0:
            continue
        n_err = int((1.0 - corr[mask]).sum())
        ucb = _clopper_pearson_ucb(n_err, k, delta_eff)
        if ucb <= alpha_target:
            cov = k / float(n)
            if cov > best_cov:
                best_cov = cov
                best_tau = float(tau)
                best_acc = 1.0 - (n_err / float(k))
                best_ucb = ucb

    return ConformalCalibration(
        alpha_target=alpha_target,
        threshold_score=round(best_tau, 5),
        val_coverage=round(100.0 * best_cov, 2),
        val_selective_acc=round(100.0 * best_acc, 2),
        n_cal=n,
        method="sgr_clopper_pearson",
        delta=delta,
        ucb_risk_pct=round(100.0 * best_ucb, 2),
    )


def calibrate_marginal_crc_abstention(
    val_confidences: Sequence[float],
    val_correct: Sequence[int],
    alpha_target: float = 0.05,
) -> ConformalCalibration:
    """Exact Marginal Conformal Risk Control (Angelopoulos et al., ICLR 2024).

    Controls marginal accepted-error loss L(tau) = 1[conf >= tau and incorrect], which is strictly
    monotone non-increasing in tau, via the finite-sample criterion:
        E[L(tau_hat)] <= alpha_target  when  (sum_i L_i(tau) + 1) / (n + 1) <= alpha_target.
    """
    confs = np.asarray(list(val_confidences), dtype=np.float64)
    corr = np.asarray(list(val_correct), dtype=np.float64)
    n = len(confs)
    if n == 0:
        return ConformalCalibration(alpha_target, 1.01, 0.0, 0.0, 0, "marginal_crc", 0.0, 100.0)

    candidates = np.unique(np.concatenate([confs, np.array([0.0, 1.01])]))
    best_tau = 1.01
    best_cov = 0.0
    best_acc = 0.0
    best_mrisk = 1.0
    for tau in sorted(candidates):
        mask = confs >= tau
        k = int(mask.sum())
        n_err = int((1.0 - corr[mask]).sum()) if k > 0 else 0
        marg_risk_bound = (n_err + 1.0) / float(n + 1)
        if marg_risk_bound <= alpha_target:
            cov = k / float(n)
            if cov >= best_cov:
                best_cov = cov
                best_tau = float(tau)
                best_acc = (1.0 - n_err / float(k)) if k > 0 else 0.0
                best_mrisk = marg_risk_bound

    return ConformalCalibration(
        alpha_target=alpha_target,
        threshold_score=round(best_tau, 5),
        val_coverage=round(100.0 * best_cov, 2),
        val_selective_acc=round(100.0 * best_acc, 2),
        n_cal=n,
        method="marginal_crc",
        delta=0.0,
        ucb_risk_pct=round(100.0 * best_mrisk, 2),
    )


def calibrate_conformal_abstention(
    val_confidences: Sequence[float],
    val_correct: Sequence[int],
    alpha_target: float = 0.15,
    delta: float = 0.05,
) -> ConformalCalibration:
    """Default selective risk calibrator: exact Selective Guaranteed Risk (Clopper-Pearson + Bonferroni)."""
    return calibrate_sgr_abstention(val_confidences, val_correct, alpha_target=alpha_target, delta=delta)


def risk_coverage_curve(
    confidences: Sequence[float],
    correct: Sequence[int],
    coverages: Sequence[float] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5),
) -> List[Dict[str, float]]:
    """Compute Risk-Coverage curve (selective accuracy and error across coverage levels)."""
    confs = np.asarray(list(confidences), dtype=np.float64)
    corr = np.asarray(list(correct), dtype=np.float64)
    n = len(confs)
    if n == 0:
        return []
    order = np.argsort(-confs)  # highest confidence first
    out: List[Dict[str, float]] = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        acc = float(corr[order[:k]].mean())
        out.append(
            {
                "coverage_pct": round(100.0 * k / n, 1),
                "selective_acc_pct": round(100.0 * acc, 2),
                "selective_risk_pct": round(100.0 * (1.0 - acc), 2),
            }
        )
    return out
