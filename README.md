# TopoZoom-R1

**Zoom Once, Defer When Unsure: Multi-Region Visual Reasoning for Ultra-High-Resolution Remote Sensing**

Runlin Li\*, Mingxu Yin, Rui Liu, Qin Peng, and Qiang Wen  
*School of Intelligent Technology, Geely University of China, Chengdu 641423, China*  
\*Corresponding author: `lirunlin@guc.edu.cn`

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](pyproject.toml)

---

## Overview

Interpreting 100-megapixel satellite and aerial imagery requires reading meter-scale visual details without losing kilometer-scale spatial layouts. Whole-image downsampling or passive token compression blurs tiny targets and degrades on unfamiliar benchmarks, whereas step-by-step single-crop zooming exceeds 30,000 input tokens, fractures global context, and still guesses blindly when uncertain.

**TopoZoom-R1** is a 7B vision–language framework built around a single operational principle: **zoom once, and defer when unsure**. Within at most one zoom round, the model either answers unambiguous global questions directly or inspects multiple lossless full-resolution regional crops side by side with a coordinate-indexed global overview (`TopoCanvas`). Immediately after visual encoding—before lengthy text generation—a 53.6 ms upfront option probability readout (`A`–`D`) applies frozen finite-sample Selective Guaranteed Risk (SGR) or Marginal Conformal Risk Control (CRC) thresholds to hand uncertain queries to human analysts instead of guessing.

<p align="center">
  <img src="assets/fig1_teaser.png" alt="TopoZoom-R1 Teaser" width="460"/>
</p>

<p align="center">
  <img src="assets/fig2_architecture.png" alt="TopoZoom-R1 Architecture" width="880"/>
</p>

---

## Key Results

All headline numbers below report **three-run means ± standard deviations** across three independent end-to-end training runs (`seeds: 20261227, 20261228, 20261229`) evaluated under unified `980/560` canvas resolution and official benchmark protocols (`3,080` queries on XLRS-Bench-lite; `1,932` queries on unseen RSHR-Bench).

### Accuracy & Input-Token Frontier

| Method | Year | XLRS Macro (%) | XLRS Open-10 (%) | XLRS Box-3 (%) | RSHR Macro (%) | RSHR Micro (%) | Avg. Input Tokens (XLRS / RSHR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *External Baselines (Reproduced)* | | | | | | | |
| Qwen2.5-VL-7B (Bare) | 2025 | 46.84 | 47.27 | 45.42 | 44.71 | 42.75 | 2,203 / 2,273 |
| Qwen2.5-VL-32B (Bare) | 2025 | 47.58 | 47.21 | 48.82 | 46.53 | 44.46 | 2,203 / 2,273 |
| GeoLLaVA-8K | 2025 | 51.27 | **52.87** | 45.92 | 38.32 | 37.37 | ~8.0K (vis) |
| PixelReasoner | 2025 | 45.74 | 46.10 | 44.54 | 43.34 | 41.93 | 9,822 / 9,480 |
| DeepEyes-7B | 2026 | 50.08 | 49.21 | 53.00 | 45.25 | 45.50 | 34,692 / 33,221 |
| Text-Before-Vision | 2026 | 50.81 | 52.00 | 46.82 | 43.73 | 42.44 | 16,884 / 16,204 |
| GeoEyes (Serial RS SOTA) | 2026 | 49.99 | 45.72 | 64.23 | 49.78 | 49.22 | 33,263 / 31,051 |
| *Proposed Framework (Ours)* | | | | | | | |
| TopoCanvas (Ours, Zero-Shot) | 2026 | 52.42 | 46.52 | 72.07 | 47.84 | 48.76 | 3,899 / 3,905 |
| **TopoZoom-R1 (Ours, 3-Run Mean)** | **2026** | **59.04 ± 0.78** | 51.84 ± 1.10 | **83.06 ± 0.52** | **58.22 ± 0.65** | **59.00 ± 0.46** | **3,708 / 3,333** |
| **3-Run Gain vs. GeoEyes** | — | **+9.05 pp** | **+6.12 pp** | **+18.83 pp** | **+8.44 pp** | **+9.78 pp** | **9.0× / 9.3× fewer** |

*(Internal stage ablations — Stage-1 Balanced SFT `58.43 ± 0.42%` XLRS / `58.61 ± 0.43%` RSHR and Stage-2 Outcome-GRPO `58.80 ± 0.59%` XLRS / `58.31 ± 0.41%` RSHR — are reported in full in Tables III and V of the paper.)*

- **Token & Latency Efficiency:** Beats GeoEyes by **+9.05 pp** Macro on XLRS-Bench-lite (`9.0×` fewer input tokens) and **+8.44 pp** Macro (`+9.78 pp` Micro) on unseen RSHR-Bench (`9.3×` fewer input tokens), running in **3.60 s/query** (including the **53.6 ms** upfront readout) at **35.3 GiB** peak VRAM on one A100-80GB GPU.
- **Calibrated Deferral (3-Run Mean):** Frozen thresholds calibrated on a disjoint 625-query split (`0/562` scene overlap with all training data) satisfy `≤ 15%` selective error across **3/3 runs** under Exact SGR (`α = 0.15, δ = 0.05`): **39.37% ± 5.56%** automation at **88.51% ± 0.92%** selective accuracy (`-61.7%` error reduction) on XLRS-Bench-lite, and **25.43% ± 5.07%** automation at **88.97% ± 3.28%** selective accuracy (`-73.2%` error reduction) on unseen RSHR-Bench.
- **Honest Mechanistic Attribution:** Multi-region `TopoCanvas` viewing plus balanced supervised training drive nearly the entire cross-benchmark leap; lightweight 240-query `CEG-GRPO` provides modest in-domain confidence sharpening (`+0.61 pp` XLRS Macro over Balanced SFT, `p = 0.0276`; `+0.21 pp` Micro over Outcome-GRPO, `p = 0.0312`) without relocating crops (`0/210`), while four-view shifted re-cropping (`M = 4`) degrades fine-grained regional tasks by `1.5–4.0 pp`.

---

## Repository Structure

```text
TopoZoom-R1/
├── assets/                          # Scrubbed paper overview & architecture figures
├── configs/                         # Exact hyperparameters and fixed 3-seed configs
│   ├── default_sft.yaml
│   ├── default_ceg_grpo.yaml
│   └── default_eval_sgr.yaml
├── src/topozoom/                    # Core Python package
│   ├── topocanvas.py                # Coordinate-indexed grid & lossless multi-region primitives
│   ├── ceg_metric.py                # Counterfactual Evidence Gain (Delta_CEG) & reward
│   ├── calib_stop.py                # Upfront entropy, Exact SGR, Marginal CRC & pooling
│   ├── eval_protocol.py             # Official XLRS-Bench-lite prompt & scoring protocol
│   ├── prompts.py                   # One-round multi-region & single-zoom prompts
│   └── rshr_loader.py               # Zero-disk-cache PyArrow loader for RSHR-Bench
├── scripts/                         # Training, evaluation, calibration, and audit entrypoints
│   ├── run_synthetic_smoke.py       # Zero-data, zero-GPU end-to-end synthetic verification
│   ├── audit_zero_leakage.py        # Stem + 64-bit dHash + MD5 cross-benchmark leakage audit
│   ├── build_balanced_sft.py        # Balanced open-scene + fine-grained SFT dataset builder
│   ├── train_sft.py                 # Stage-1 LoRA supervised fine-tuning (DDP)
│   ├── train_ceg_grpo.py            # Stage-2 split-GPU CEG-GRPO / Outcome-GRPO RL
│   ├── eval_selective_risk.py       # Calibration + OOS Exact SGR / Marginal CRC evaluation
│   ├── eval_multiturn_rshr.py       # Stateful 3-turn MTEM@1 dialog evaluation on RSHR-Bench
│   ├── eval_counterfactual_evidence.py # Paired Delta_CEG counterfactual audit
│   └── benchmark_latency.py         # Isolated single-GPU latency & VRAM profiler
└── tests/                           # Zero-GPU pytest suite
```

---

## Installation

Core package (CPU/synthetic verification and unit tests):

```bash
git clone https://github.com/Arnold0824/TopoZoom-R1.git
cd TopoZoom-R1
pip install -e ".[dev]"
```

Full GPU training and vLLM inference environment (tested on NVIDIA A100-80GB with CUDA 12.x):

```bash
pip install -r requirements.txt
pip install -e .
```

---

## Quickstart (Zero-Data, Zero-GPU Smoke Test)

Verify `TopoCanvas` grid/cropping, pixel-matched counterfactual blurs, `Delta_CEG` reward ordering, exact Clopper-Pearson SGR, Marginal CRC, and the PyArrow RSHR loader end-to-end on synthetic UHR imagery:

```bash
python3 scripts/run_synthetic_smoke.py --synthetic
pytest -q
```

---

## Reproducing Training, Calibration, and Evaluation

Set dataset and backbone environment variables (matching `configs/default_*.yaml`):

```bash
export BASE_MODEL_PATH="Qwen/Qwen2.5-VL-7B-Instruct"
export XLRS_ROOT="/path/to/XLRS-Bench-lite"
export RSHR_ROOT="/path/to/RSHR-Bench"
export GEOLLAVA_ROOT="/path/to/GeoLLaVA-Data"
export VRSBENCH_ROOT="/path/to/VRSBench"
```

### 1. Zero-Leakage Audit & Balanced SFT Dataset Construction

```bash
python3 scripts/audit_zero_leakage.py \
  --xlrs-dir "${XLRS_ROOT}" \
  --rshr-dir "${RSHR_ROOT}" \
  --geollava-dir "${GEOLLAVA_ROOT}" \
  --vrsbench-dir "${VRSBENCH_ROOT}" \
  --compute-dhash \
  --out-json ./outputs/zero_leakage_audit.json

python3 scripts/build_balanced_sft.py \
  --open-pool ./outputs/splits/open_train_pool.jsonl \
  --fine-grained-sft ./outputs/splits/fine_grained_sft.jsonl \
  --calibration-jsonl ./outputs/splits/calibration_disjoint.jsonl \
  --out-dir ./outputs/balanced_sft \
  --seed 20261227
```

### 2. Stage-1 Balanced LoRA SFT (2× A100-80GB, `configs/default_sft.yaml`)

```bash
torchrun --nproc_per_node=2 scripts/train_sft.py \
  --model-path "${BASE_MODEL_PATH}" \
  --train-jsonl ./outputs/balanced_sft/balanced_sft_train.jsonl \
  --val-jsonl ./outputs/splits/calibration_disjoint.jsonl \
  --output-dir ./checkpoints/stage1_sft_s20261227 \
  --merge-output-dir ./checkpoints/stage1_sft_merged_s20261227 \
  --seed 20261227 --epochs 2 --grad-accum 16 --lr 1.5e-4 \
  --lora-r 64 --lora-alpha 128
```

### 3. Stage-2 Lightweight CEG-GRPO RL (`configs/default_ceg_grpo.yaml`)

```bash
python3 scripts/train_ceg_grpo.py \
  --sft-model-path ./checkpoints/stage1_sft_merged_s20261227 \
  --open-pool-jsonl ./outputs/splits/open_train_pool.jsonl \
  --calibration-jsonl ./outputs/splits/calibration_disjoint.jsonl \
  --output-dir ./checkpoints/stage2_ceg_s20261227 \
  --merge-output-dir ./checkpoints/stage2_ceg_merged_s20261227 \
  --seed 20261227 --max-queries 240 --group-size 4 --grad-accum-queries 4 \
  --lr 2e-5 --kl-beta 0.04 --const-norm-len 48.0 \
  --alpha-evid 0.35 --lambda-cost 0.02
```

*(Set `--alpha-evid 0.0` with identical hyperparameters and seed to run the matched Outcome-GRPO ablation. Repeat across seeds `20261227`, `20261228`, and `20261229` for three-seed replication.)*

### 4. Disjoint Calibration & Out-of-Sample Selective Risk Evaluation (`configs/default_eval_sgr.yaml`)

```bash
# Fit frozen Exact SGR and Marginal CRC thresholds on the disjoint calibration split
python3 scripts/eval_selective_risk.py \
  --dataset calibration \
  --calibration-jsonl ./outputs/splits/calibration_disjoint.jsonl \
  --model-path ./checkpoints/stage2_ceg_merged_s20261227 \
  --output-dir ./outputs/eval_sgr \
  --run-name cal_split \
  --global-max-side 980 --crop-max-side 560 --num-views 1

# Evaluate one-round M=1 + 53.6 ms upfront deferral on XLRS-Bench-lite and RSHR-Bench
python3 scripts/eval_selective_risk.py \
  --dataset xlrs --data-dir "${XLRS_ROOT}" \
  --model-path ./checkpoints/stage2_ceg_merged_s20261227 \
  --calib-json ./outputs/eval_sgr/selective_risk_thresholds.json \
  --output-dir ./outputs/eval_sgr --run-name xlrs_m1 --num-views 1

python3 scripts/eval_selective_risk.py \
  --dataset rshr --data-dir "${RSHR_ROOT}" \
  --model-path ./checkpoints/stage2_ceg_merged_s20261227 \
  --calib-json ./outputs/eval_sgr/selective_risk_thresholds.json \
  --output-dir ./outputs/eval_sgr --run-name rshr_m1 --num-views 1
```

### 5. Stateful Multi-Turn Dialogs, Counterfactual Audit & Single-GPU Latency

```bash
# Stateful 3-turn MTEM@1 on RSHR-Bench (114 dialogs, 342 turns)
python3 scripts/eval_multiturn_rshr.py \
  --model-path ./checkpoints/stage2_ceg_merged_s20261227 \
  --mode topozoom --data-dir "${RSHR_ROOT}" \
  --output-dir ./outputs/eval_mt --run-name topozoom_mt

# Isolated 1x A100 latency and upfront readout benchmark (104 stratified XLRS queries)
python3 scripts/benchmark_latency.py \
  --method topozoom_m1_precot \
  --model-path ./checkpoints/stage2_ceg_merged_s20261227 \
  --data-dir "${XLRS_ROOT}" \
  --out-json ./outputs/latency_m1_precot.json

# Paired counterfactual Delta_CEG audit
python3 scripts/eval_counterfactual_evidence.py \
  --predictions-jsonl ./outputs/eval_sgr/xlrs_m1.jsonl \
  --model-path ./checkpoints/stage1_sft_merged_s20261227 \
  --data-dir "${XLRS_ROOT}" \
  --output-dir ./outputs/ceg_audit --run-name paired_ceg --use-xml-answer
```

---

## Citation

If you find TopoZoom-R1 useful in your research, please cite:

```bibtex
@article{li2027topozoom,
  title     = {Zoom Once, Defer When Unsure: Multi-Region Visual Reasoning for Ultra-High-Resolution Remote Sensing},
  author    = {Li, Runlin and Yin, Mingxu and Liu, Rui and Peng, Qin and Wen, Qiang},
  journal   = {IEEE Transactions on Geoscience and Remote Sensing},
  note      = {Manuscript under review},
  year      = {2027},
  url       = {https://github.com/Arnold0824/TopoZoom-R1}
}
```

---

## License

Released under the [MIT License](LICENSE).
