# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Qwen3-32B TP2 FlashAttention batch invariance on gfx936."""

from __future__ import annotations

import json
import math
import struct
import uuid
from pathlib import Path

import pytest

from tests.fixtures.resources import TestResources as HcuTestResources
from tests.integration.model_runtime import require_gfx_arch, require_model_runtime
from tests.integration.server.openai_server import (
    OpenAIServer,
    serve_openai_protocol_model,
)

PROMPTS = Path(__file__).with_name("qwen3_fa_prompts.json")
LIMIT = 256


def _cases():
    questions = (0, 1, 2, 3)
    for repeat in range(3):
        for question in questions:
            yield "single", repeat, (question,)
        yield "fixed", repeat, questions
    for shift in questions:
        yield "rotate", shift, questions[shift:] + questions[:shift]
    for repeat in range(3):
        for question in questions:
            yield "same", repeat, (question,) * 4


def _result(choice, prompt):
    assert choice["prompt_token_ids"] == prompt
    ids = choice["token_ids"]
    lp = choice["logprobs"]["token_logprobs"]
    assert len(ids) == len(lp) == LIMIT
    assert all(type(token) is int and token >= 0 for token in ids)
    assert all(type(x) in (int, float) and math.isfinite(x) for x in lp)
    assert choice["finish_reason"] in ("stop", "length")
    assert isinstance(choice["text"], str)
    # Also distinguish signed zero after restoring the raw FP32 representation.
    return (
        ids,
        choice["text"],
        lp,
        struct.pack(f"!{LIMIT}f", *lp),
        choice["finish_reason"],
        choice.get("stop_reason"),
    )


def _run_round(server: OpenAIServer, questions, *, isolated: bool):
    rows = {}
    cached = 0
    for case, repeat, batch in _cases():
        prompts = [questions[q] for q in batch]
        payload = {
            "model": server.model_name,
            "prompt": prompts[0] if len(batch) == 1 else prompts,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "max_tokens": LIMIT,
            "logprobs": 0,
            "return_token_ids": True,
            "add_special_tokens": False,
        }
        if isolated:
            # The four slots of one HTTP request still share a salt.
            payload["cache_salt"] = uuid.uuid4().hex
        response = server.post("/v1/completions", payload, timeout_s=600)
        assert response.status == 200, (case, repeat, response.status, server.log_path)
        usage = response.body["usage"]
        assert usage["completion_tokens"] == LIMIT * len(batch)
        cached += (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        choices = sorted(response.body["choices"], key=lambda c: c["index"])
        assert [c["index"] for c in choices] == list(range(len(batch)))
        for slot, choice in enumerate(choices):
            key = (case, repeat, batch[slot], slot)
            assert key not in rows
            rows[key] = _result(choice, prompts[slot])
    assert len(rows) == 88
    return rows, cached


def _compare(shared, isolated):
    assert shared.keys() == isolated.keys() and len(shared) == 88
    counts = {}
    failures = []
    for name, rows in (("default", shared), ("salted", isolated)):
        matches = []
        for key, row in rows.items():
            case, repeat, q, _ = key
            if case == "fixed":
                equal = row == rows["single", repeat, q, 0]
                matches.append(equal)
                if not equal:
                    failures.append((name, *key))
        assert len(matches) == 12
        counts[name + "_single_vs_fixed"] = sum(matches)
    mismatches = [key for key in shared if shared[key] != isolated[key]]
    counts["cross_round"] = len(shared) - len(mismatches)
    failures.extend(("cross_round", *key) for key in mismatches)
    return counts, failures


@pytest.mark.hcu
@pytest.mark.model
@pytest.mark.multi_hcu
@pytest.mark.hcu_count(2)
@pytest.mark.slow
@pytest.mark.parametrize("kv", ["auto", "fp8_e5m2"], ids=["bf16", "fp8_e5m2"])
def test_qwen3_fa_batch_invariance(
    kv: str, hcu_test_resources: HcuTestResources, monkeypatch: pytest.MonkeyPatch
) -> None:
    require_gfx_arch("gfx936", "Qwen3-32B FA BI")
    model = require_model_runtime(
        hcu_test_resources,
        env_name="VLLM_HCU_QWEN3_32B_MODEL",
        relative_path="qwen3/Qwen3-32B",
        label="Qwen3-32B",
        hcu_count=2,
    )
    questions = json.loads(PROMPTS.read_text(encoding="utf-8"))
    assert [len(q) for q in questions] == [72, 71, 71, 72]
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("FA_BATCH_INVARIANCE_ENABLE", "1")
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "HND")
    monkeypatch.setenv("VLLM_USE_NN", "0")
    args = [
        "--host",
        "127.0.0.1",
        "--seed",
        "42",
        "--dtype",
        "bfloat16",
        "--generation-config",
        "vllm",
        "--logprobs-mode",
        "raw_logprobs",
        "--enable-prompt-tokens-details",
        "--tensor-parallel-size",
        "2",
        "--attention-backend",
        "FLASH_ATTN",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--reasoning-parser",
        "qwen3",
        "--max-num-batched-tokens",
        "16384",
        "--max-num-seqs",
        "64",
        "--enable-prefix-caching",
    ]
    if kv != "auto":
        args.extend(["--kv-cache-dtype", kv])
    with serve_openai_protocol_model(
        model, required_hcu_count=2, use_protocol_defaults=False, extra_args=args
    ) as server:
        shared, shared_hits = _run_round(server, questions, isolated=False)
        isolated, isolated_hits = _run_round(server, questions, isolated=True)

    counts, failures = _compare(shared, isolated)
    report = {
        "kv_cache_dtype": kv,
        "matches": counts,
        "cached_tokens": {"default": shared_hits, "salted": isolated_hits},
        "first_mismatches": failures[:5],
    }
    path = server.log_path.with_name(f"qwen3-fa-{kv}.json")
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    assert not failures, (report, path)
