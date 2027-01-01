"""Counterfactual Evidence Gain (CEG) metric and CEG-GRPO reward computation.

Implements:
  Delta_CEG(tau) = log p_ref(y* | I_global, {I_crop^(k)}, q)
                 - log p_ref(y* | I_global, {I_blur^(k)}, q)
and the verifiable composite trajectory reward used in CEG-GRPO.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


@dataclass
class CEGRewardConfig:
    """Hyperparameters for the CEG-GRPO composite trajectory reward."""

    alpha_fmt: float = 0.15
    alpha_evid: float = 0.35
    delta_margin: float = 0.05
    tau_scale: float = 0.50
    lambda_cost: float = 0.02
    lucky_guess_threshold: float = 0.05  # Delta_CEG <= threshold on a correct zoomed answer


def compute_delta_ceg_from_logprobs(
    logprob_highres: float,
    logprob_blur: float,
) -> float:
    """Exact counterfactual log-likelihood gain Delta_CEG."""
    return float(logprob_highres) - float(logprob_blur)


def compute_ceg_grpo_reward(
    r_ans: float,
    r_fmt: float,
    delta_ceg: float,
    k_tokens_cost: float,
    cfg: Optional[CEGRewardConfig] = None,
) -> Dict[str, float]:
    """Compute composite CEG-GRPO reward and component breakdown.

    R(tau) = R_ans + alpha_fmt * R_fmt
           + alpha_evid * I[R_ans > 0] * tanh(max(0, Delta_CEG - delta) / tau_s)
           - lambda_cost * K_tokens
    """
    c = cfg or CEGRewardConfig()
    if r_ans > 0.0:
        excess = max(0.0, float(delta_ceg) - c.delta_margin)
        evid_term = c.alpha_evid * math.tanh(excess / max(1e-6, c.tau_scale))
    else:
        evid_term = 0.0
    fmt_term = c.alpha_fmt * float(r_fmt)
    cost_term = c.lambda_cost * max(0.0, float(k_tokens_cost))
    total = float(r_ans) + fmt_term + evid_term - cost_term
    return {
        "total_reward": total,
        "r_ans": float(r_ans),
        "r_fmt_term": fmt_term,
        "r_evid_term": evid_term,
        "r_cost_term": -cost_term,
        "delta_ceg": float(delta_ceg),
    }


def summarize_ceg_diagnostics(
    delta_ceg_values: Sequence[float],
    prob_highres_values: Optional[Sequence[float]] = None,
    prob_blur_values: Optional[Sequence[float]] = None,
    lucky_guess_threshold: float = 0.05,
    strong_evidence_threshold: float = 0.30,
) -> Dict[str, float]:
    """Summarize Counterfactual Evidence Gain distribution on zoomed answers.

    Quantifies the fraction of low-evidence correct predictions
    (Delta_CEG <= lucky_guess_threshold) versus strong high-resolution visual rescues.
    """
    arr = np.asarray(list(delta_ceg_values), dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}

    n = int(arr.size)
    non_positive_frac = float(np.mean(arr <= 0.0))
    lucky_guess_frac = float(np.mean(arr <= lucky_guess_threshold))
    strong_evid_frac = float(np.mean(arr >= strong_evidence_threshold))

    out: Dict[str, float] = {
        "n": n,
        "mean_delta_ceg": round(float(np.mean(arr)), 4),
        "median_delta_ceg": round(float(np.median(arr)), 4),
        "std_delta_ceg": round(float(np.std(arr)), 4),
        "p10_delta_ceg": round(float(np.percentile(arr, 10)), 4),
        "p25_delta_ceg": round(float(np.percentile(arr, 25)), 4),
        "p75_delta_ceg": round(float(np.percentile(arr, 75)), 4),
        "p90_delta_ceg": round(float(np.percentile(arr, 90)), 4),
        "frac_non_positive_ceg": round(100.0 * non_positive_frac, 2),
        "frac_lucky_guess_le_0p05": round(100.0 * lucky_guess_frac, 2),
        "frac_strong_visual_evid_ge_0p30": round(100.0 * strong_evid_frac, 2),
    }
    if prob_highres_values is not None and prob_blur_values is not None:
        ph = np.asarray(list(prob_highres_values), dtype=np.float64)
        pb = np.asarray(list(prob_blur_values), dtype=np.float64)
        if ph.size == n and pb.size == n:
            out["mean_prob_highres"] = round(float(np.mean(ph)), 4)
            out["mean_prob_blur"] = round(float(np.mean(pb)), 4)
            out["mean_prob_gain_pp"] = round(100.0 * float(np.mean(ph - pb)), 2)
    return out


def sequence_target_logprob_from_logits(
    logits,
    target_token_ids: Sequence[int],
    prompt_len: int,
) -> Tuple[float, float]:
    """Compute exact sum log p(y* | context) and exp(mean logp) from causal LM logits.

    Args:
        logits: Tensor of shape [1, seq_len, vocab_size] (float32 or bf16).
        target_token_ids: Token IDs of the target answer string appended after prompt_len.
        prompt_len: Number of context tokens preceding target_token_ids.

    Returns:
        (sum_logprob, geom_mean_prob)
    """
    import torch
    import torch.nn.functional as F

    if not target_token_ids:
        raise ValueError("target_token_ids must be non-empty.")

    # Token at position (prompt_len + j) is predicted by logits at (prompt_len + j - 1)
    n_tok = len(target_token_ids)
    start_pos = prompt_len - 1
    end_pos = prompt_len - 1 + n_tok
    if start_pos < 0 or end_pos > logits.shape[1]:
        raise ValueError(
            f"Logits slice [{start_pos}:{end_pos}] out of bounds for seq_len={logits.shape[1]}"
        )

    step_logits = logits[0, start_pos:end_pos, :].float()
    log_probs = F.log_softmax(step_logits, dim=-1)
    idx = torch.tensor(list(target_token_ids), dtype=torch.long, device=log_probs.device)
    token_lps = log_probs.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    sum_lp = float(token_lps.sum().item())
    mean_lp = float(token_lps.mean().item())
    return sum_lp, float(math.exp(mean_lp))
