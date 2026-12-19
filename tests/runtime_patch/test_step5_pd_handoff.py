# SPDX-License-Identifier: Apache-2.0
"""Offline checks of the 128K handoff verifier, including its saved verdict."""
import io
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import urllib.request

import pytest


@pytest.fixture
def handoff(monkeypatch, tmp_path):
    path = Path(__file__).parents[2] / "benchmarks/step5_pd128/verify_step5_fixed128k_pd_handoff_20261109.py"
    verify = runpy.run_path(str(path))["verify"]
    tokenizer = SimpleNamespace(
        eos_token_id=2,
        apply_chat_template=lambda messages, **kw: messages[0]["content"],
        encode=lambda text, **kw: [ord(c) for c in text],
    )
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)))
    groups = [{"name": "p0", "url": "http://prefill"}]
    state = SimpleNamespace(groups=groups, baseline=[10, 11, 2] + [3] * 5,
                            pd=[[10] + [99] * 7] * 2, prompts={})

    def reply(request, timeout):
        payload = json.loads(request.data)
        assert payload["temperature"] == 0 and payload["ignore_eos"]
        assert len(payload["prompt"]) == 131072
        group = request.get_header("X-step5-validation-group")
        if request.host == "prefill":
            tokens = [10]
            key = "prefill"
        elif group:
            assert request.full_url == state.endpoint.rstrip("/") + "/v1/completions"
            tokens = state.pd[len(state.prompts.get(group, []))]
            key = group
        else:
            assert request.full_url == state.reference.rstrip("/") + "/v1/completions"
            tokens = state.baseline
            key = "reference"
        state.prompts.setdefault(key, []).append(payload["prompt"])
        assert payload["max_tokens"] == (1 if request.host == "prefill" else 8)
        data = {"choices": [{"token_ids": tokens}], "usage": {"prompt_tokens": 131072}}
        return io.BytesIO(json.dumps(data).encode())

    monkeypatch.setattr(urllib.request, "build_opener", lambda *a: SimpleNamespace(open=reply))
    def run(*, endpoint="http://proxy", reference_endpoint=None):
        state.endpoint, state.reference = endpoint, reference_endpoint
        return verify(groups, endpoint, tmp_path, 80, "model", reference_endpoint=reference_endpoint)

    state.run = run
    state.record = lambda kind: json.loads((tmp_path / f"{kind}-80-p0.json").read_text())[0]
    return state


def test_repeatable_wrong_suffix_is_not_a_golden_result(handoff, tmp_path):
    summary = handoff.run()["p0"]
    assert "exact" not in summary and not list(tmp_path.glob("golden-*"))
    assert summary["first_token_match"] and summary["repeatable"]
    assert "exact" not in handoff.record("handoff")


@pytest.mark.parametrize("with_reference", [False, True])
def test_old_golden_cannot_be_mistaken_for_a_new_run(handoff, tmp_path, with_reference):
    handoff.pd = [handoff.baseline] * 2
    assert handoff.run(reference_endpoint="http://reference")["p0"]["exact"]
    original = handoff.record("golden")
    handoff.prompts.clear()
    handoff.pd = [[10] + [99] * 7] * 2
    with pytest.raises(FileExistsError, match="golden-80-p0"):
        handoff.run(reference_endpoint="http://reference" if with_reference else None)
    assert handoff.record("golden") == original
    assert not handoff.prompts and not list(tmp_path.glob("handoff-*"))


def test_repeatable_but_wrong_continuation_fails_independent_check(handoff):
    with pytest.raises(AssertionError):
        handoff.run(reference_endpoint="http://reference")
    record = handoff.record("golden")
    assert record["first_token_match"] and record["repeatable"] and not record["exact"]
    assert record["reference"] == handoff.baseline
    assert handoff.prompts["reference"] == handoff.prompts["prefill"]
    assert handoff.prompts["p0"] == handoff.prompts["reference"] * 2


@pytest.mark.parametrize("bad_run", [None, 0, 1])
def test_only_tokens_through_eos_must_match_for_both_runs(handoff, bad_run):
    handoff.pd = [[10, 11, 2] + [tail] * 5 for tail in (4, 5)]
    if bad_run is None:
        assert handoff.run(reference_endpoint="http://reference")["p0"]["exact"]
    else:
        handoff.pd[bad_run][1] = 12
        with pytest.raises(AssertionError):
            handoff.run(reference_endpoint="http://reference")
    assert handoff.record("golden")["exact"] is (bad_run is None)


def test_no_group_is_silently_omitted(handoff):
    handoff.groups.extend(dict(name=f"p{i}", url="http://prefill") for i in range(1, 4))
    assert set(handoff.run()) == {"p0", "p1", "p2", "p3"}


@pytest.mark.parametrize("names", [[], ["p0", "p0"]])
def test_invalid_group_list_rejected_before_requests(handoff, names):
    handoff.groups[:] = [dict(name=name, url="http://prefill") for name in names]
    with pytest.raises(ValueError):
        handoff.run()
    assert not handoff.prompts


@pytest.mark.parametrize("endpoint,reference", [
    ("http://proxy", "http://PROXY:80/"),
    ("http://proxy", "http://%50roxy/"),
    ("http://[2001:db8::1]:8080", "http://[2001:0db8:0:0:0:0:0:1]:8080"),
    ("http://[2001:0db8:0:0:0:0:0:1]:8080", "http://[2001:db8::1]:8080"),
    ("https://[FE80::1%25eth0]/Case", "https://[fe80:0:0::1%25eth0]:443/Case/"),
    ("http://[::ffff:192.0.2.1]", "http://[::ffff:c000:201]"),
])
def test_proxy_cannot_be_its_own_reference(handoff, tmp_path, endpoint, reference):
    handoff.baseline = handoff.pd[0]
    with pytest.raises(ValueError, match="cannot be the PD proxy"):
        handoff.run(endpoint=endpoint, reference_endpoint=reference)
    assert not handoff.prompts
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("reference", [
    "https://[fe80::2%25eth0]/Case",
    "https://[fe80::1%25eth1]/Case",
    "https://[fe80::1%25Eth0]/Case",
    "https://[fe80::1%25eth0]:8443/Case",
    "https://[fe80::1%25eth0]/case",
])
def test_distinct_ipv6_reference_checks_the_continuation(handoff, reference):
    with pytest.raises(AssertionError):
        handoff.run(endpoint="https://[fe80::1%25eth0]/Case", reference_endpoint=reference)
    assert handoff.record("golden")["exact"] is False


@pytest.mark.parametrize("tokens", [[11] * 8, [10] * 7, "01234567", [10] + [None] * 7])
def test_handoff_rejects_wrong_first_token_and_invalid_responses(handoff, tokens):
    handoff.pd = [tokens, tokens]
    with pytest.raises((AssertionError, ValueError)):
        handoff.run()
