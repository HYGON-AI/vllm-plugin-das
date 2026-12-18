# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Opt-in Qwen3.6-35B-A3B-W4A8 profile for a single gfx936.

This module runs during plugin discovery, before backend modules cache flags.
Keep it dependency-light. The serving recipe is exclusive to the shortcut.
"""

import os

PROFILE = "VLLM_HCU_QWEN36_PERF_OPT"

# Reproduce the 51802421 settings. An explicit per-feature value wins.
_DEFAULTS = {
    # Attention and cache layout
    "VLLM_KV_CACHE_LAYOUT": "NHD",
    "VLLM_HCU_DISABLE_QSA": "0",
    "VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
    "VLLM_HCU_FLASH_ATTN_SPLIT_PD": "1",
    "VLLM_HCU_FLASH_ATTN_PREFILL_DIRECT_KV": "1",
    "VLLM_HCU_FLASH_ATTN_D256_NATIVE_PA": "1",
    "VLLM_HCU_FLASH_ATTN_PREFILL_WORKSPACE": "1",
    # Vision encoder
    "VLLM_HCU_VISION_POS_EMBED_REUSE": "1",
    "VLLM_HCU_VISION_COMPILE_BLOCK": "1",
    "VLLM_HCU_VISION_AUTOTUNE_NORM": "1",
    "VLLM_HCU_VISION_INLINE_ROPE": "1",
    "VLLM_HCU_VISION_COORD": "1",
    "VLLM_HCU_VISION_FLAT_MLP": "1",
    "VLLM_HCU_VISION_FLAT_QKV": "1",
    "VLLM_HCU_VISION_FLAT_PROJ": "1",
    "VLLM_HCU_VISION_SPLIT_ROPE": "1",
    # MoE, language model and GDN
    "VLLM_HCU_SHARED_EXPERTS_EARLY_LAUNCH": "1",
    "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD": "65536",
    "VLLM_HCU_QWEN35_QK": "1",
    "VLLM_HCU_QWEN_LAST_QUERY": "1",
    "VLLM_HCU_GDN_PREFILL_LAYOUT": "1",
    "VLLM_HCU_GDN_PREFILL_CONV": "0",
    "VLLM_HCU_GDN_PREFILL_CK": "1",
    "VLLM_HCU_GDN_MIXED_CK": "1",
    "VLLM_HCU_PREFILL_AITER_INT8": "1",
    # Mixed-batch scheduling and prefix reuse
    "VLLM_HCU_MIXED_SINGLE_ADMIT": "1",
    "VLLM_HCU_MIXED_PACK_BUDGET": "30000",
    "VLLM_HCU_MIXED_LIMIT_BLOCKS": "18",
    "VLLM_HCU_QWEN_PREFIX_PAGE": "1216",
    "VLLM_HCU_PRIVATE_PROMPT_END": "1",
}


def apply_qwen36_profile() -> None:
    """Fill missing flags only, so spawned workers inherit the same settings."""
    if os.environ.get(PROFILE, "0").lower() not in ("1", "true"):
        return
    for key, value in _DEFAULTS.items():
        os.environ.setdefault(key, value)


def main() -> None:
    """Launch the fixed single-card recipe in a fresh vLLM interpreter."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Serve Qwen3.6-35B-A3B-W4A8 on one gfx936 (localhost)."
    )
    parser.add_argument("model", help="path to the Qwen3.6 checkpoint")
    parser.add_argument("--port", type=int, default=17110)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in the range 1..65535")

    # 1052 logical blocks assume 1216-token pages (19 physical pages each).
    if os.environ.get(PROFILE, "1").lower() not in ("1", "true"):
        parser.error(f"shortcut requires {PROFILE}=1; use vllm serve for other settings")
    if os.environ.get("VLLM_HCU_QWEN_PREFIX_PAGE", "1216") != "1216":
        parser.error("shortcut requires 1216-token pages; use vllm serve to resize")
    os.environ.setdefault(PROFILE, "1")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    selectors = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    if not any(key in os.environ for key in selectors):
        os.environ["HIP_VISIBLE_DEVICES"] = "0"
    apply_qwen36_profile()

    # Expand the profile before vLLM or torch can read and cache any values.
    argv = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", args.model,
        "--host", "127.0.0.1", "--port", str(args.port),
        "--tensor-parallel-size", "1", "--attention-backend", "FLASH_ATTN",
        "--moe-backend", "aiter", "--kv-cache-dtype", "auto",
        "--enable-prefix-caching", "--mamba-cache-mode", "align",
        "--prefix-match-unit", "64", "--enable-mamba-fine-grained-prefix-cache",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3", "--max-num-batched-tokens", "65536",
        "--max-model-len", "40960", "--max-num-seqs", "64",
        "--mm-shm-cache-max-object-size-mb", "512", "--mm-encoder-tp-mode", "data",
        "--mm-processor-cache-type", "shm", "--gpu-memory-utilization", "0.92",
        "--media-io-kwargs", '{"video":{"num_frames":128,"fps":1,"max_frames":128}}',
        "--limit-mm-per-prompt", '{"video":1}', "--num-gpu-blocks-override", "1052",
    ]
    if args.trust_remote_code:
        argv.append("--trust-remote-code")
    os.execv(sys.executable, argv)
