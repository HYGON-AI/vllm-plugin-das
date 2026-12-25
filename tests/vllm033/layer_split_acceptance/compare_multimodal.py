# SPDX-License-Identifier: Apache-2.0
"""Offline eight-HCU V4.1 image comparison. Without --run, only check fixtures and plan."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
# PCP width, Layer Split, async scheduling. W4A8 requires TP1 in all four runs.
MODES = {
    "dp8": (1, False, False),
    "replicated": (8, False, False),
    "split_sync": (8, True, False),
    "split_async": (8, True, True),
}
IMAGES = {
    "ocr": "ce2c17beaad5b9a873807f05da3d889c6801801527dfb59f362206ae68bb90dd",
    "blue": "e48e74074b581505f8499c84526a77f0587bf0eef9e9009d13ce8ebe0404f51e",
}
# Hash the expanded token IDs from the original 1214 chat responses.
PROMPTS = {
    "ocr": "870c98b106cebc514066621967ccd59a7ff19cde69338912386fbd99aabe9d0a",
    "mixed_text": "8a62a89c6e52de47d95aaceaa525a0adfe0bb01f11b8ba8de907a0a78a41100e",
    "mixed_image": "b9e1d9d3ef5e8272c9abab2bb8f7b36328bc98a41787bc3fd835f02371d5c7bd",
}
EXPECTED = {"ocr": "5993", "mixed_text": "banana", "mixed_image": "blue"}
CHAT_KWARGS = {"thinking_mode": "chat", "enable_thinking": False}
IMAGE_ID = 129264
BUDGET = 32768


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def messages():
    def image(key):
        raw = (HERE / (key + ".png")).read_bytes()
        if digest(raw) != IMAGES[key]:
            raise ValueError(f"Unexpected image bytes: {key}")
        url = "data:image/png;base64," + base64.b64encode(raw).decode()
        return {"type": "image_url", "image_url": {"url": url}}

    def user(*parts):
        content = [{"type": "text", "text": x} if isinstance(x, str) else x for x in parts]
        return [{"role": "user", "content": content}]

    return {
        "ocr": user(image("ocr"), "Read the four digits shown. Output just the digits."),
        "mixed_text": user("Ignore filler:" + " sand" * 745 + "\nReturn just the word banana."),
        "mixed_image": user("Disregard padding:" + " moss" * 525, image("blue"),
                            "What is the solid color of the image? Reply with one English color word only."),
    }


def tail_prompt():
    from PIL import Image

    # 672 / (14 * 3) = 16, hence 16 * (16 + 1) + 2 = 274 image positions.
    # Use a raw token prompt: a rendered chat suffix would exceed the four-token tail.
    ids = [0, 128803] + [271] * 32495 + [IMAGE_ID, 128804]
    return {"prompt_token_ids": ids, "multi_modal_data": {"image": Image.new("RGB", (672, 672), "red")}}


def options(mode):
    pcp, split, asynchronous = MODES[mode]
    return dict(
        tensor_parallel_size=1, prefill_context_parallel_size=pcp,
        enable_expert_parallel=True, all2all_backend="deepep_high_throughput",
        moe_backend="deep_gemm", enforce_eager=True, dtype="bfloat16",
        max_model_len=40960, max_num_seqs=8, max_num_batched_tokens=BUDGET,
        enable_chunked_prefill=True, disable_chunked_mm_input=False,
        enable_prefix_caching=False, async_scheduling=asynchronous,
        block_size=64, swa_bounded_replay=True, seed=0,
        engram_config={"cpu_offload": True, "dp_shared_memory": False,
                       "embedding_across_dp": pcp == 1, "use_thp": False},
        additional_config={"hcu_layer_split": {"enabled": True}} if split else {},
    )


def record(output):
    ids = list(output.prompt_token_ids)
    choice, = output.outputs
    pos = [i for i, token in enumerate(ids) if token == IMAGE_ID]
    return dict(prompt_len=len(ids), prompt_sha256=digest(json.dumps(ids).encode()),
                image_span=[pos[0], pos[-1] + 1] if pos else None, image_tokens=len(pos),
                answer=choice.text.strip(), tokens=list(choice.token_ids),
                finish=choice.finish_reason)


def exercise(llm, scheduler):
    from vllm import SamplingParams

    cases = messages()
    params = SamplingParams(temperature=0, top_p=1, max_tokens=40, seed=0)
    # Probe the first sampled token after the split without a chat-format suffix.
    probe = SamplingParams(temperature=0, top_p=1, max_tokens=1, seed=0)
    rows, steps = {}, {}
    schedule = scheduler.schedule

    def observe(*args, **kwargs):
        result = schedule(*args, **kwargs)
        # Snapshot before the engine consumes the mutable scheduler output.
        if result.num_scheduled_tokens:
            trace.append(dict(result.num_scheduled_tokens))
        return result

    with patch.object(scheduler, "schedule", observe):
        for names in (("ocr",), ("mixed_text", "mixed_image"), ("tail4",)):
            trace = steps[names[0]] = []
            if names == ("tail4",):
                outputs = llm.generate([tail_prompt()], probe, use_tqdm=False)
            else:
                outputs = llm.chat([cases[name] for name in names], params,
                                   chat_template_kwargs=dict(CHAT_KWARGS), use_tqdm=False)
            for name, output in zip(names, outputs, strict=True):
                rows[name] = record(output)
    return dict(rows=rows, steps=steps)


def verify(run):
    rows, steps = run["rows"], run["steps"]
    errors = []
    for name in PROMPTS:
        row = rows[name]
        if not row["tokens"] or row["finish"] != "stop":
            errors.append(f"{name}: missing or truncated generation")
        if row["prompt_sha256"] != PROMPTS[name]:
            errors.append(f"{name}: rendered prompt changed")
    tail = rows["tail4"]
    if len(tail["tokens"]) != 1 or tail["finish"] not in ("length", "stop"):
        errors.append("tail4: expected one sampled token")
    if (tail["image_span"], tail["image_tokens"], tail["prompt_len"]) != ([32497, 32771], 274, 32772):
        errors.append("tail4: wrong image span or length")
    chunks = steps["tail4"][:2]
    if (len(chunks) != 2 or chunks[0].keys() != chunks[1].keys()
            or [list(step.values()) for step in chunks] != [[BUDGET], [4]]):
        errors.append("tail4: expected two prefill steps of 32768 and 4 for one request")
    mixed = steps["mixed_text"]
    if not mixed or sorted(mixed[0].values()) != [737, 759]:
        errors.append("mixed: image and text did not prefill together")
    return errors


def compare(runs):
    ref = runs["dp8"]["rows"]
    summary = {}
    for mode, run in runs.items():
        rows = run["rows"]
        mismatch = [name for name in ref if any(
            rows[name][field] != ref[name][field] for field in ("prompt_sha256", "tokens", "answer")
        )]
        wrong = [name for name, expected in EXPECTED.items()
                 if rows[name]["answer"].lower() != expected]
        summary[mode] = dict(evidence_errors=verify(run), differs_from_dp8=mismatch,
                             wrong_answers=wrong, ocr=rows["ocr"]["answer"])
    return summary


def worker(rank, mode, model, output, port):
    # Offline SPMD: vLLM reads these before choosing the rank's local device.
    pcp, split, asynchronous = MODES[mode]
    dp = 8 // pcp
    os.environ.update(
        VLLM_DP_SIZE=str(dp), VLLM_DP_RANK=str(rank), VLLM_DP_RANK_LOCAL=str(rank),
        VLLM_DP_MASTER_IP="127.0.0.1", VLLM_DP_MASTER_PORT=str(port),
        VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_HCU_DSV41_ENGRAM_HOST="1", VLLM_HCU_DSV41_PCP_ATTENTION=str(int(pcp > 1)),
        VLLM_HCU_DSV41_SLO_SCHEDULING="0", AX_TRA155_SPF="0",
        HCU_ADAPTER_HOST="vllm", VLLM_PLUGINS="hcu_adapter",
    )
    from vllm import LLM

    llm = LLM(model=str(model), **options(mode))
    engine = llm.llm_engine
    try:
        cfg = engine.vllm_config
        p, s = cfg.parallel_config, cfg.scheduler_config
        scheduler = engine.engine_core.engine_core.scheduler
        actual = (p.tensor_parallel_size, p.data_parallel_size, p.prefill_context_parallel_size,
                  p.enable_expert_parallel, s.async_scheduling, s.max_num_batched_tokens,
                  s.enable_chunked_prefill, s.disable_chunked_mm_input, cfg.cache_config.enable_prefix_caching,
                  (cfg.additional_config or {}).get("hcu_layer_split", {}).get("enabled", False))
        if (actual != (1, dp, pcp, True, asynchronous, BUDGET, True, False, False, split)
                or p.data_parallel_rank != rank or cfg.model_config.quantization != "hcu_dsv41_ct_w4a8"):
            raise RuntimeError(f"{mode}: unexpected engine configuration {actual}")
        if split:
            expected = "IndependentAsyncScheduler" if asynchronous else "IndependentScheduler"
            if type(scheduler).__name__ != expected:
                raise RuntimeError(f"{mode}: expected {expected}, got {type(scheduler).__name__}")
        run = exercise(llm, scheduler)
        run.update(mode=mode, rank=rank, scheduler=type(scheduler).__name__,
                   quantization=cfg.model_config.quantization, topology=actual)
        dump(output / f"{mode}-{rank}.json", run)
    finally:
        engine.engine_core.shutdown()


def require_idle():
    import gpu_guard

    cards = gpu_guard.inventory()
    if len(cards) != 8:
        raise RuntimeError("Expected one eight-card host")
    gpu_guard.require_idle(gpu_guard.snapshot(cards, cards), idle_mib=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local V4.1 Flash 1214 W4A8 directory")
    parser.add_argument("--output", type=Path, help="new directory for the four runs")
    parser.add_argument("--run", action="store_true", help="use all eight idle HCUs")
    args = parser.parse_args()
    model = args.model.resolve(strict=True)
    messages()
    files = ("config.json", "model.safetensors.index.json", "tokenizer.json",
             "tokenizer_config.json", "chat_template.jinja")
    fingerprints = {f: digest((model / f).read_bytes()) for f in files}
    plan = dict(model=str(model), files=fingerprints, images=IMAGES, chat_kwargs=CHAT_KWARGS,
                modes={m: dict(dp=8 // MODES[m][0], engine=options(m)) for m in MODES})
    print(json.dumps(plan, indent=2), flush=True)
    if not args.run:
        return 0
    if not args.output:
        parser.error("--run requires --output")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "plan.json", plan)
    runs = {}
    for mode, (pcp, _, _) in MODES.items():
        require_idle()
        from torch.multiprocessing import spawn

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        print(f"Running {mode}", flush=True)
        # A fresh interpreter per engine keeps plugin activation and DP state isolated.
        spawn(worker, args=(mode, model, out, port), nprocs=8 // pcp, join=True)
        for rank in range(8 // pcp):
            key = mode if rank == 0 else f"{mode}-rank{rank}"
            runs[key] = json.loads((out / f"{mode}-{rank}.json").read_text(encoding="utf-8"))
        # Preserve completed comparisons if a subsequent engine fails to start.
        summary = compare(runs)
        dump(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return int(any(row["evidence_errors"] or row["wrong_answers"] or row["differs_from_dp8"]
                   for row in summary.values()))


if __name__ == "__main__":
    sys.exit(main())
