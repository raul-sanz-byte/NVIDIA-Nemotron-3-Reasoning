# NVIDIA Nemotron-3 Reasoning Challenge: Blackwell SM 12.0 Pipeline

This repository contains the training and fine-tuning pipeline for the **NVIDIA Nemotron-3 Reasoning Challenge**, specifically optimized for Blackwell GPU architecture (SM 12.0) on the Kaggle platform.

## Overview

The notebook implements a robust pipeline for fine-tuning the `nemotron-3-nano-30b-a3b-bf16` model. It features:
- **Phase 0 (EDA):** Puzzle classification and answer distribution analysis.
- **Phase 1 (SFT):** Supervised Fine-Tuning on gold answers using LoRA (r=32).
- **Phase 2 (GRPO):** Group Relative Policy Optimization (GRPO) with a custom multi-reward structure.

## Critical Technical Fixes for Blackwell SM 12.0

Due to compatibility constraints on the Blackwell architecture, several manual interventions are required. These are fully automated in the pipeline:

1. **RMSNorm Bypass:** Replaces the Triton-accelerated `rmsnorm_fn` with a pure-PyTorch fallback.
2. **PTXAS Management:** Copies the Blackwell-compatible PTXAS binary to a writable `/tmp` directory.
3. **Mamba3 Stubbing:** Stubs `mamba_ssm.modules.mamba3` to prevent crashes caused by C++ extensions not compiled for SM 12.0.
4. **Fast Path Disablement:** Explicitly disables the Nemotron-H fast path after model loading.
5. **Triton Version Spoofing:** Configures environment variables and spoofs the Triton version to ensure successful JIT compilation.

## Requirements

To run this pipeline successfully:
- **Data Sources:** 
    - `nvidia-nemotron-3-reasoning-challenge`
    - `nvidia-nemotron-offline-packages`
    - `models/metric/nemotron-3-nano-30b-a3b-bf16/transformers/default`
    - `ryanholbrook/nvidia-utility-script` (CRITICAL)

## GRPO Reward Signals

The reinforcement learning phase utilizes three reward functions to shape the model's reasoning:
- **`reward_correct_answer` (+1.0):** Rewards exact or numerically tolerant matches to the ground truth.
- **`reward_has_boxed` (+0.2):** Encourages correct formatting of the final answer.
- **`reward_length` (±0.05–0.1):** Penalizes trivial or overly verbose completions.

## Submission

The notebook automatically generates and validates a `submission.zip` archive containing:
- `adapter_model.safetensors`
- `adapter_config.json`
- `README.md`

All steps are validated for compatibility with the competition constraints, including a verified LoRA rank of 32 or less.
README.md
Displaying README.md.
