# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Qwen3-32B TP2 FlashAttention batch invariance on gfx936."""

from __future__ import annotations

import json
import math
import re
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


def _run_round(server: OpenAIServer, questions, *, isolated: bool, progress=None):
    rows = {}
    cached = 0
    if progress is None:
        progress = {}
    for case, repeat, batch in _cases():
        prompts = [questions[q] for q in batch]
        payload = {
            "model": server.model_name,
            "prompt": prompts[0] if len(batch) == 1 else prompts,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "max_tokens": LIMIT,
            "min_tokens": LIMIT,
            "ignore_eos": True,
            "logprobs": 0,
            "return_token_ids": True,
            "add_special_tokens": False,
        }
        if isolated:
            # The four slots of one HTTP request still share a salt.
            payload["cache_salt"] = uuid.uuid4().hex
        progress.clear()
        progress.update(case=case, repeat=repeat, batch=batch, check="HTTP request")
        response = server.post("/v1/completions", payload, timeout_s=600)
        progress["http_status"] = response.status
        assert response.status == 200, (case, repeat, response.status, server.log_path)
        progress["check"] = "completion token count"
        usage = response.body["usage"]
        assert usage["completion_tokens"] == LIMIT * len(batch)
        progress["check"] = "cached_tokens metadata"
        hits = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        context = (isolated, case, repeat, batch, hits)
        assert type(hits) is int and hits >= 0, ("invalid cached_tokens", context)
        progress["cached_tokens"] = hits
        # Only singletons exclude legitimate reuse within the same HTTP call.
        if case == "single":
            if isolated:
                progress["check"] = "salted singleton must miss"
                assert hits == 0, ("salted cache hit", context)
            elif repeat:
                progress["check"] = "repeated singleton must hit"
                assert hits > 0, ("missing prefix reuse", context)
        cached += hits
        progress["check"] = "completion choices"
        choices = sorted(response.body["choices"], key=lambda c: c["index"])
        assert [c["index"] for c in choices] == list(range(len(batch)))
        for slot, choice in enumerate(choices):
            progress["slot"] = slot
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
        matches = 0
        fixed_matches = 0
        for key, row in rows.items():
            case, repeat, q, _ = key
            # Use a stable reference even if both rounds drift at the same repeat.
            if row == shared["single", 0, q, 0]:
                matches += 1
            else:
                failures.append((name, *key))
            if case == "fixed":
                fixed_matches += row == rows["single", repeat, q, 0]
        counts[name + "_single_vs_fixed"] = fixed_matches
        counts[name + "_vs_reference"] = matches
    mismatches = [key for key in shared if shared[key] != isolated[key]]
    counts["cross_round"] = len(shared) - len(mismatches)
    failures.extend(("cross_round", *key) for key in mismatches)
    return counts, failures


def _run_and_report(server: OpenAIServer, questions, kv: str, *, probe: str):
    path = server.log_path.with_name(f"qwen3-fa-{kv}.json")
    progress = {}
    report = {"kv_cache_dtype": kv, "cached_tokens": {}}
    stage = "default"
    try:
        shared, hits = _run_round(server, questions, isolated=False, progress=progress)
        report["cached_tokens"][stage] = hits
        stage = "salted"
        isolated, hits = _run_round(server, questions, isolated=True, progress=progress)
        report["cached_tokens"][stage] = hits
        stage = "comparison"
        progress.clear()
        counts, failures = _compare(shared, isolated)
        report.update(matches=counts, first_mismatches=failures[:5])
        assert not failures, (report, path)
        stage = "public FA BI dispatch"
        dtype = "bfloat16" if kv == "auto" else "float8_e5m2"
        marker = re.compile(rf"public FA BI {probe} torch\.{dtype} rank=(\d+)\b")
        with server.log_path.open(encoding="utf-8", errors="replace") as log:
            ranks = {rank for line in log for rank in marker.findall(line)}
        report["public_bi_ranks"] = sorted(ranks)
        assert ranks == {"0", "1"}, (stage, ranks, server.log_path)
    except Exception as exc:
        # CI publishes this JSON. Keep raw responses and exceptions in pytest logs.
        report["error"] = {"stage": stage, "type": type(exc).__name__, **progress}
        raise
    finally:
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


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
    monkeypatch.setenv("VLLM_HCU_USE_FLASH_ATTN_VARLEN", "1")
    monkeypatch.delenv("VLLM_HCU_USE_FLASH_ATTN_UNIFIED", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_FLASH_ATTN", raising=False)
    # Ignore receipts from any earlier server using the same log file.
    probe = uuid.uuid4().hex
    monkeypatch.setenv("HCU_CI_FA_BI_PROBE", probe)

    # Check the installed plugin and the flag read by FA at import time.
    from vllm_hcu.v1.attention.backends.fa_utils import _public_fa_bi_enabled

    if not _public_fa_bi_enabled():
        pytest.fail("The installed plugin has not enabled the gfx936 public FA BI path")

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
        _run_and_report(server, questions, kv, probe=probe)
