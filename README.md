# How Can Driving World Models Do Counterfactual Prediction?

[![arXiv](https://img.shields.io/badge/arXiv-2608.11601-b31b1b.svg)](https://arxiv.org/abs/2608.11601)
[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1f4e79.svg)](https://aaai.org/)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-DrivingWM--CF-ffcc00.svg)](https://huggingface.co/datasets/jiaruzhang/DrivingWM-CF)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official benchmark and method implementation for **"How Can Driving World Models Do Counterfactual Prediction?"** (*Jiaru Zhang, Can Cui, Yi Xu, Xin Ye, Ruqi Zhang, Ziran Wang*).

<p align="center">
  <img src="assets/demo.gif" width="100%" alt="Direct prediction misses a car that the recorded log shows emerging; our training-free pipeline recovers it">
</p>

## Overview

Driving world models are widely treated as counterfactual simulators for recorded driving logs: given an observed episode, they are queried with an alternative ego trajectory $`a'`$ (e.g., accelerating or braking to a stop) to ask *what would have happened*.

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="Counterfactual prediction vs. direct action-conditioned prediction">
</p>

Standard practice feeds the model only the shared history $`H`$ and the alternative action $`a'`$, sampling a **direct prediction** $`B \sim p(Y \mid H, a')`$. However, in counterfactual analysis, the **factual continuation** $`F^+`$ after the shared history is already observed evidence about the realized episode. In Pearl's causal hierarchy, direct prediction and counterfactual prediction target two distinct quantities:

```math
p(Y \mid H, a') = \int p(Y \mid w, a')\, p(w \mid H)\, dw \qquad \text{vs.} \qquad p(Y_{a'} \mid H, F^+) = \int p(Y \mid w, a')\, p(w \mid H, F^+)\, dw.
```

Because direct prediction infers the world $`w`$ from $`H`$ alone, it mixes over $`p(w \mid H)`$ and ignores any information revealed only in $`F^+`$ (such as an occluded vehicle emerging from a side street or an adjacent car cutting in). A rung-3 counterfactual prediction follows the three-step recipe of **abduction, action, and prediction**. Letting $`G`$ denote the mechanism that maps the world $`w`$ and an action to an outcome (so the observation arose as $`F^+ = G(w, a_{\mathrm{obs}})`$):

```math
\underbrace{w \sim p(w \mid H, F^+)}_{\text{abduction}} \;\longrightarrow\; \underbrace{a'}_{\text{action}} \;\longrightarrow\; \underbrace{Y_{a'} = G(w, a')}_{\text{prediction}}.
```

To make this gap measurable and actionable, this repository provides:

**1. A Matched CARLA Counterfactual Benchmark** (`benchmark/`): $`186`$ vehicle cases across three towns (`Town01`, `Town03`, `Town10HD`) and three scenario types (`side_street_emerge`, `lead_cut_in`, `lead_brake`). Each case pairs a factual driving log $`(F, a_{\mathrm{obs}})`$ with a replayed counterfactual ground truth $`P`$ under $`a'`$ and an event-free null reference $`U`$, enabling a calibrated **recovered fraction** metric:

```math
\mathrm{Rec}(\hat{Y}) = \frac{\Delta(\hat{Y}) - \Delta(U)}{\Delta(P) - \Delta(U)}, \qquad \Delta(\hat{Y}) = s(\hat{Y}, P) - s(\hat{Y}, U),
```

where $`s`$ is the frame-averaged cosine similarity of frozen DINOv2 or CLIP embeddings over the prediction window, $`\mathrm{Rec}(U) = 0`$ (complete event omission), and $`\mathrm{Rec}(P) = 1`$ (exact event recovery), alongside framewise perceptual distance ($`\mathrm{LPIPS}`$ to $`P`$).

**2. A Training-Free Counterfactual Pipeline for Frozen World Models** (`method/`, `vista_adapter/`, `dw_adapter/`): Instantiates abduction, action, and prediction in four inference-time stages—**Abduce**, **Transport**, **Complete**, and **Combine**.

<p align="center">
  <img src="assets/overview.png" width="98%" alt="Overview of our four-stage counterfactual prediction pipeline">
</p>

We hope this work draws attention to the gap and motivates better counterfactual prediction methods for driving world models.

## Layout

```
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── assets/                             # Demo GIF and paper figures used in this README
├── benchmark/                          # Matched CARLA counterfactual benchmark
│   ├── benchmark.py                    # Model-agnostic dataset API & case enumeration
│   ├── discover_all_scenarios.py       # Placement discovery across CARLA maps
│   ├── scripted_scenarios_lib.py       # Deterministic open-loop NPC event definitions
│   ├── scripted_scenario_runner.py     # Synchronous CARLA outcome capture (F, P, U)
│   ├── vista_twin_run.py               # Camera rig, trajectory retiming & capture helpers
│   ├── add_descriptions.py             # Natural-language scenario summary generator
│   ├── score_case_semantic.py          # Single-case semantic preference Δ (DINOv2 & CLIP)
│   └── score_semantic.py               # Batch semantic scorer (Δ & recovered fraction Rec)
├── method/                             # Training-free counterfactual pipeline
│   ├── protocol.py                     # Locked inference hyperparameters
│   ├── core.py                         # Abduce (ground-calibrated depth) & Transport (z-buffer splat)
│   ├── multiframe.py                   # Multi-frame agreement refinement (MF)
│   ├── dw_transform.py                 # DrivingWorld 512x256 aspect-crop transform
│   ├── run_full.py                     # Sharded full-benchmark Abduce + Transport runner
│   ├── run_pasteback.py                # Combine stage (feathered evidence restoration + color match)
│   └── score_lpips.py                  # Framewise LPIPS evaluation against P
├── vista_adapter/                      # Frozen Vista (latent diffusion) direct B & Complete stage
│   ├── save_B_benchmark.py             # Direct prediction B on Vista
│   ├── harmonize_transport.py          # Masked EDM denoising completion (SDEdit + RePaint)
│   └── vista_sampling.py               # EDM Euler sampler (cond-frame pinning)
└── dw_adapter/                         # Frozen DrivingWorld (autoregressive VQ) direct B & Complete stage
    ├── adapt_scripted_for_dw.py        # Stages benchmark cases for DrivingWorld's loader
    ├── gen_videovq_conf_carla.py       # DrivingWorld CARLA inference configuration
    ├── model_clamp.patch               # 6-line VQ token-clamping hook (required for Complete)
    ├── test_carla_b0.py                # Direct prediction B on DrivingWorld
    ├── harmonize_transport_dw.py       # Token-clamped autoregressive completion
    └── data_carla/dataset_carla.py     # CARLA sequence dataset wrapper
```

## Setup

```bash
pip install -r requirements.txt
```

Install this into a **separate environment** for this repository. Step 2 below runs in this repository's environment and fills the depth cache (`evaluations/_depth_cache/`); the Vista / DrivingWorld stages (Steps 1 and 3) run in their own official environments, and Step 3 only reads that cache (so run Step 2 before Step 3).

Encoder and depth weights (`DINOv2 ViT-B/14` via `timm`, `CLIP ViT-L/14` via `open_clip_torch`, `LPIPS-AlexNet` via `lpips`, and `Depth Anything V2 Small` via Hugging Face `transformers`) are downloaded automatically on first run.

Frozen world-model checkpoints are obtained from their official repositories:
- **Vista:** [OpenDriveLab/Vista](https://github.com/OpenDriveLab/Vista)
- **DrivingWorld:** [YvanYin/DrivingWorld](https://github.com/YvanYin/DrivingWorld) — place both `world_model.pth` and the video tokenizer `vqvae.pt` under `./pretrained_models/` as described in its README.
- **CARLA 0.9.15** *(only needed to regenerate or extend the benchmark from scratch)*: [carla.org](https://github.com/carla-simulator/carla/releases/tag/0.9.15)

## Benchmark Dataset

Download **DrivingWM-CF** from Hugging Face ([`jiaruzhang/DrivingWM-CF`](https://huggingface.co/datasets/jiaruzhang/DrivingWM-CF)) and extract it under `./data/scripted_benchmark/dataset/` (or set `SCRIPTED_BENCHMARK_DATA` to its parent directory):

```bash
mkdir -p data/scripted_benchmark/dataset
hf download jiaruzhang/DrivingWM-CF DrivingWM-CF_v1.tar.gz --repo-type dataset --local-dir .
# or, without the hf CLI:
# wget https://huggingface.co/datasets/jiaruzhang/DrivingWM-CF/resolve/main/DrivingWM-CF_v1.tar.gz
tar -xzf DrivingWM-CF_v1.tar.gz -C data/scripted_benchmark/dataset/
```

Extracted layout:

```
data/scripted_benchmark/dataset/cases/<case_id>/
├── factual_frames/000..024.png         # F: recorded factual episode under a_obs
├── counterfactual_frames/000..024.png  # P: same world replayed under target a' (held-out GT)
├── unpaired_frames/000..024.png        # U: same target a', scripted event suppressed (null)
└── meta.json                           # Synchronized trajectories, poses & scenario spec
```

Frames `000..014` form the shared history $`H`$; frames `015..024` form the $`10`$-frame prediction window. To evaluate any world model on the benchmark, write its predicted window frames to `$SCRIPTED_BENCHMARK_DATA/evaluations/<model_name>/<case_id>/pred_00..09.png` (default `data/scripted_benchmark/evaluations/...`) and run `python benchmark/score_semantic.py --wm <model_name>`.

To regenerate or extend the benchmark in CARLA 0.9.15, run `benchmark/discover_all_scenarios.py` to discover map placements, followed by `benchmark/scripted_scenario_runner.py` with the CARLA server already on the catalog's map (use `--filter-town` when a catalog spans several towns; the runner refuses to capture if the loaded map does not match).

## Running the Counterfactual Pipeline

Some stages run from inside the Vista / DrivingWorld repositories (often in a new shell with a different conda environment), so set **absolute** paths and keep them exported in every shell you use. The adapter scripts also add `$CF_ROOT/method` and `$CF_ROOT/benchmark` to their import path automatically when `CF_ROOT` is set:

```bash
export CF_ROOT=$(pwd)                                       # this repository
export SCRIPTED_BENCHMARK_DATA=$CF_ROOT/data/scripted_benchmark
export PYTHONPATH=$CF_ROOT/method:$CF_ROOT/benchmark:$PYTHONPATH
export CF_MULTIFRAME=1   # multi-frame transport (Tr+MF); unset for the single-frame ablation (Tr)
```

All outputs are written to `$SCRIPTED_BENCHMARK_DATA/evaluations/<name>/<case_id>/pred_00..09.png`.

1. **Direct prediction `B`:**
   - **Vista** (writes `evaluations/vista/`): copy `vista_adapter/*` into the Vista repository root, then run `python save_B_benchmark.py` there.
   - **DrivingWorld** (writes `evaluations/drivingworld/`): inside the DrivingWorld repository, apply the 6-line clamping hook (`git apply $CF_ROOT/dw_adapter/model_clamp.patch`; it leaves direct prediction unchanged and is required by the Complete stage in Step 3), copy `dw_adapter/gen_videovq_conf_carla.py` into `configs/drivingworld_v1/` and the remaining `dw_adapter/` files (including `data_carla/`) into `tools/`, then run:
     ```bash
     python tools/adapt_scripted_for_dw.py --dw-root /tmp/scripted_dw_in
     python tools/test_carla_b0.py \
         --config configs/drivingworld_v1/gen_videovq_conf_carla.py \
         --load_path ./pretrained_models/world_model.pth \
         --carla-root /tmp/scripted_dw_in \
         --save-root $SCRIPTED_BENCHMARK_DATA/evaluations/drivingworld
     ```

2. **Abduce & Transport (`Tr+MF`):**
   ```bash
   python method/run_full.py            # add --wm vista or --wm dw to run a single world model
   ```

3. **Complete (`Cm`):**
   ```bash
   # Vista repository root (masked EDM denoising from schedule index 14)
   python harmonize_transport.py

   # DrivingWorld repository root (clamped VQ tokens where evidence coverage >= 60%)
   python tools/harmonize_transport_dw.py \
       --config configs/drivingworld_v1/gen_videovq_conf_carla.py \
       --load_path ./pretrained_models/world_model.pth
   ```

4. **Combine (`Cb`):**
   ```bash
   python method/run_pasteback.py --wm both
   ```

5. **Evaluate (`Rec_D`, `Rec_C`, and `LPIPS`):**
   ```bash
   python benchmark/score_semantic.py --wm transport_vista_final_mf
   python benchmark/score_semantic.py --wm transport_dw_final_mf
   python method/score_lpips.py transport_vista_final_mf
   python method/score_lpips.py transport_dw_final_mf
   ```

   The direct-prediction baselines are scored the same way with `vista` and `drivingworld` as the evaluation name.

<p align="center">
  <img src="assets/qualitative.png" width="96%" alt="Qualitative comparison on Vista and DrivingWorld">
</p>

## Reference

If you find our benchmark, analysis, or code helpful, please consider citing:

```bibtex
@inproceedings{zhang2027counterfactual,
  title={How Can Driving World Models Do Counterfactual Prediction?},
  author={Zhang, Jiaru and Cui, Can and Xu, Yi and Ye, Xin and Zhang, Ruqi and Wang, Ziran},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```
