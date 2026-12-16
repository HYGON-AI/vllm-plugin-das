"""Read vLLM 0.33 counters from one role's Prometheus text snapshots."""

import math
import re


_METRICS = {
    "vllm:request_success_total": "requests",
    "vllm:prompt_tokens_total": "prompt_tokens",
    "vllm:generation_tokens_total": "generated",
    "vllm:prefix_cache_queries_total": "queries",
    "vllm:prefix_cache_hits_total": "hits",
    "vllm:external_prefix_cache_hits_total": "external_hits",
    "vllm:num_preemptions_total": "preemptions",
    "vllm:request_prefill_kv_computed_tokens_sum": "computed",
    "vllm:spec_decode_num_accepted_tokens_total": "accepted",
    "vllm:spec_decode_num_draft_tokens_total": "drafts",
    "vllm:num_requests_running": "running",
    "vllm:num_requests_waiting": "waiting",
}
_SOURCE = "vllm:prompt_tokens_by_source_total"
_GAUGES = {"running", "waiting"}
_SAMPLE = re.compile(r'^(vllm:\w+)(?:\{((?:"(?:[^"\\]|\\.)*"|[^"}])*)\})?\s+(\S+)')
_LABEL = re.compile(r'(\w+)\s*=\s*"((?:[^"\\]|\\.)*)"')


def parse(text):
    """Sum across engines. Keep each engine's prefix query count in by_rank."""
    result = dict.fromkeys(_METRICS.values())
    by_rank = {}
    local_compute = None
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        sample = _SAMPLE.match(line)
        if not sample:
            continue
        name, labels, raw = sample.groups()
        if name not in _METRICS and name != _SOURCE:
            continue
        try:
            value = float(raw)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        if value.is_integer():
            value = int(value)
        if name == _SOURCE:
            if dict(_LABEL.findall(labels or "")).get("source") == "local_compute":
                local_compute = (local_compute or 0) + value
            continue
        key = _METRICS[name]
        if key == "requests":
            reason = dict(_LABEL.findall(labels or "")).get("finished_reason")
            # vLLM exports aborted and failed requests under request_success_total.
            if reason in ("abort", "error"):
                value = 0
        if key == "queries":
            tags = dict(_LABEL.findall(labels or ""))
            rank = tags.get("dp_rank") or tags.get("engine") or tags.get("rank")
            if rank is not None:
                by_rank[rank] = by_rank.get(rank, 0) + value
        result[key] = (result[key] or 0) + value
    if result["computed"] is None:
        result["computed"] = local_compute
    result["by_rank"] = by_rank
    return result


def _increase(start, end):
    # A missing snapshot or a counter reset cannot establish a valid interval.
    if start is None or end is None or end < start:
        return None
    return end - start


def delta(before_text, after_text):
    """Return interval counts and the final running and waiting gauges."""
    before = parse(before_text)
    after = parse(after_text)
    result = {
        key: after[key] if key in _GAUGES else _increase(before[key], after[key])
        for key in _METRICS.values()
    }
    start, end = before["by_rank"], after["by_rank"]
    result["by_rank"] = {
        rank: _increase(start.get(rank), end.get(rank))
        for rank in sorted(start.keys() | end.keys())
    }
    return result
