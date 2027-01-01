"""TopoZoom-R1: One-Round Multi-Region Visual Reasoning and Selective Risk Control."""

__version__ = "1.0.0"

from .calib_stop import (
    ConformalCalibration,
    aggregate_ceg_weighted_votes,
    calibrate_conformal_abstention,
    calibrate_marginal_crc_abstention,
    calibrate_sgr_abstention,
    choice_distribution_from_logprobs,
    jitter_boxes_for_view,
    predictive_entropy,
    risk_coverage_curve,
)
from .ceg_metric import (
    CEGRewardConfig,
    compute_ceg_grpo_reward,
    compute_delta_ceg_from_logprobs,
    sequence_target_logprob_from_logits,
    summarize_ceg_diagnostics,
)
from .topocanvas import (
    CropRecord,
    TopoCanvasSession,
    ZoomAction,
    ZoomObservation,
    clamp_and_validate_box,
    compose_sub_box,
    draw_topology_grid,
    ensure_rgb,
    norm_box_to_pixels,
    parse_zoom_action,
    resize_keep_aspect,
    stamp_crop_header,
)

__all__ = [
    "__version__",
    "CEGRewardConfig",
    "ConformalCalibration",
    "CropRecord",
    "TopoCanvasSession",
    "ZoomAction",
    "ZoomObservation",
    "aggregate_ceg_weighted_votes",
    "calibrate_conformal_abstention",
    "calibrate_marginal_crc_abstention",
    "calibrate_sgr_abstention",
    "choice_distribution_from_logprobs",
    "clamp_and_validate_box",
    "compose_sub_box",
    "compute_ceg_grpo_reward",
    "compute_delta_ceg_from_logprobs",
    "draw_topology_grid",
    "ensure_rgb",
    "jitter_boxes_for_view",
    "norm_box_to_pixels",
    "parse_zoom_action",
    "predictive_entropy",
    "resize_keep_aspect",
    "risk_coverage_curve",
    "sequence_target_logprob_from_logits",
    "stamp_crop_header",
    "summarize_ceg_diagnostics",
]
