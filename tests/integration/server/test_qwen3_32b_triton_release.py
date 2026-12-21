# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Cold first-token regression for Qwen3-32B against a matched H20 run."""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from decimal import Decimal
from pathlib import Path

import pytest

from tests.fixtures.resources import TestResources as HcuTestResources
from tests.integration.model_runtime import require_gfx_arch, require_model_runtime
from tests.integration.server.openai_server import (
    OpenAIServer,
    serve_openai_protocol_model,
)

REFERENCE_FILE = Path(__file__).with_name("qwen3_32b_triton_h20_reference.json")
MODEL_ENV = "VLLM_HCU_QWEN3_32B_MODEL"
STRICT_LOGPROB_ENV = "VLLM_HCU_QWEN3_TRITON_STRICT_LOGPROB"
LOGPROB_LIMIT = Decimal("0.0001")
CACHE_METRIC = "vllm:prefix_cache_hits_total"


def _cache_hits(metrics: str, *, allow_uninitialized: bool = False) -> float:
    hits = []
    for line in metrics.splitlines():
        if line.startswith((CACHE_METRIC + "{", CACHE_METRIC + " ")):
            value = float(
                line.rsplit("}", 1)[-1].split()[0] if "}" in line else line.split()[1]
            )
            assert math.isfinite(value) and value >= 0, line
            hits.append(value)
    assert hits or (allow_uninitialized and f"# HELP {CACHE_METRIC} " in metrics), (
        f"Missing {CACHE_METRIC} in /metrics"
    )
    return sum(hits)


def _request(server: OpenAIServer, tokens: list[int]) -> tuple[int, float]:
    before = server.get_text("/metrics")
    assert before.status == 200, server.log_path
    response = server.post(
        "/v1/completions",
        {
            "model": server.model_name,
            "prompt": [tokens],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "seed": 42,
            "n": 1,
            "max_tokens": 1,
            "logprobs": 0,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
            "stream": False,
            "cache_salt": uuid.uuid4().hex,
        },
    )
    assert response.status == 200, (response.body, server.log_path)
    after = server.get_text("/metrics")
    assert after.status == 200, server.log_path
    assert _cache_hits(after.text) == _cache_hits(
        before.text, allow_uninitialized=True
    ), "Expected a cold request"
    (choice,) = response.body["choices"]
    assert choice["prompt_token_ids"] == tokens
    assert response.body["usage"]["prompt_tokens"] == len(tokens)
    assert response.body["usage"]["completion_tokens"] == 1
    (token_id,) = choice["token_ids"]
    (logprob,) = choice["logprobs"]["token_logprobs"]
    assert type(token_id) is int and token_id >= 0
    assert type(logprob) in (float, int) and math.isfinite(logprob) and logprob <= 0
    return token_id, float(logprob)


def _score(
    actual: tuple[int, float],
    repeat: tuple[int, float],
    h20_token_id: int,
    h20_logprob: str,
) -> dict:
    token_id, logprob = actual
    id_match = token_id == h20_token_id
    error = abs(Decimal(str(logprob)) - Decimal(h20_logprob)) if id_match else None
    return {
        "token_id": token_id,
        "logprob": logprob,
        "repeat_token_id": repeat[0],
        "repeat_logprob": repeat[1],
        "h20_token_id": h20_token_id,
        "h20_logprob": h20_logprob,
        "id_match": id_match,
        "same_device_repeat": token_id == repeat[0]
        and logprob.hex() == repeat[1].hex(),
        "logprob_abs_error": str(error) if error is not None else None,
        "logprob_within_limit": error is not None and error < LOGPROB_LIMIT,
    }


@pytest.mark.hcu
@pytest.mark.model
@pytest.mark.hcu_count(1)
@pytest.mark.slow
def test_qwen3_32b_triton_first_token_release(
    hcu_test_resources: HcuTestResources,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strict_logprob = os.environ.get(STRICT_LOGPROB_ENV, "0")
    assert strict_logprob in ("0", "1"), f"Set {STRICT_LOGPROB_ENV} to 0 or 1"
    require_gfx_arch("gfx936", "Qwen3-32B Triton first-token test")
    model_path = require_model_runtime(
        hcu_test_resources,
        env_name=MODEL_ENV,
        relative_path="qwen3/Qwen3-32B",
        label="Qwen3-32B",
    )
    fixture = json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))
    for name, expected in fixture["model_hashes"].items():
        assert (
            hashlib.sha256((model_path / name).read_bytes()).hexdigest() == expected
        ), name
    config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    config_bytes = json.dumps(config, sort_keys=True).encode()
    assert hashlib.sha256(config_bytes).hexdigest() == fixture["config_sha256"]

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_USE_NN", "0")
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "HND")
    monkeypatch.setenv("VLLM_HCU_PROTOCOL_GPU_MEMORY_UTILIZATION", "0.985")
    extra_args = [
        "--host",
        "127.0.0.1",
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "bfloat16",
        "--attention-backend",
        "TRITON_ATTN",
        "--kv-cache-dtype",
        "fp8_e4m3",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--reasoning-parser",
        "qwen3",
        "--max-model-len",
        "2048",
        "--max-num-batched-tokens",
        "1024",
        "--max-num-seqs",
        "64",
    ]
    cases = fixture["cases"]
    assert len(cases) == 4
    with serve_openai_protocol_model(model_path, extra_args=extra_args) as server:
        baseline = [_request(server, case["prompt_token_ids"]) for case in cases]
        repeats = [_request(server, case["prompt_token_ids"]) for case in cases]

    rows = [
        {
            "name": case["name"],
            **_score(actual, repeat, case["token_id"], case["logprob"]),
        }
        for case, actual, repeat in zip(cases, baseline, repeats, strict=True)
    ]
    report = {
        "reference": fixture["reference"],
        "report_logprob_only": strict_logprob == "0",
        "logprob_abs_limit_exclusive": str(LOGPROB_LIMIT),
        "token_id_matches": sum(row["id_match"] for row in rows),
        "same_device_repeats": sum(row["same_device_repeat"] for row in rows),
        "logprob_within_limit": sum(row["logprob_within_limit"] for row in rows),
        "rows": rows,
    }
    report_path = server.log_path.with_name("qwen3-triton-first-token.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Qwen3-32B release report: {report_path}\n{json.dumps(report, indent=2)}")
    assert report["token_id_matches"] == len(rows), report_path
    assert report["same_device_repeats"] == len(rows), report_path
    if strict_logprob == "1":
        assert report["logprob_within_limit"] == len(rows), report_path
