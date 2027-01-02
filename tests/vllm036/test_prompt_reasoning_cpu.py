# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for a rendered prompt that leaves reasoning open."""

import pytest

from vllm.reasoning import ReasoningParserManager, register_lazy_reasoning_parsers
from vllm.reasoning.deepseek_r1_reasoning_parser import DeepSeekR1ReasoningParser
from vllm.reasoning.deepseek_v3_reasoning_parser import DeepSeekV3ReasoningParser
from vllm.reasoning.hy_v3_reasoning_parser import HYV3ReasoningParser

from hcu_vllm_das.prompt_reasoning import (
    PromptDeepSeekV3ReasoningParser, PromptHYV3ReasoningParser, PromptReasoningParser,
)
from hcu_vllm_das.reasoning_registration import install


class Tokenizer:
    def __init__(self, suffix=""):
        self.init_kwargs = {"token_suffix": suffix}

    def get_vocab(self):
        return {"<think>": 10, "</think>": 11,
                "<think:opensource>": 30, "</think:opensource>": 31}

    def decode(self, ids):
        return "".join({12: "\n", 13: " "}.get(token, "word") for token in ids)


@pytest.fixture
def registry(monkeypatch):
    manager = ReasoningParserManager
    # Collection can already have activated the Plugin. Rebuild Core's real
    # aliases in private maps, then restore the caller's maps on teardown.
    monkeypatch.setattr(manager, "reasoning_parsers", {})
    monkeypatch.setattr(manager, "lazy_parsers", {})
    register_lazy_reasoning_parsers()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    return manager


@pytest.mark.parametrize(("alias", "core", "patched"), [
    ("deepseek_r1", DeepSeekR1ReasoningParser, PromptReasoningParser),
    ("deepseek_v3", DeepSeekV3ReasoningParser, PromptDeepSeekV3ReasoningParser),
    ("hy_v3", HYV3ReasoningParser, PromptHYV3ReasoningParser),
])
def test_stock_registration_only(registry, alias, core, patched):
    before = dict(registry.lazy_parsers)
    assert before[alias] == (core.__module__, core.__name__)
    install(alias)
    install(alias)
    cls = registry.get_reasoning_parser(alias)
    assert cls is patched
    assert registry.lazy_parsers == {**before, alias: (cls.__module__, cls.__name__)}
    assert cls.extract_reasoning is core.extract_reasoning
    assert cls.extract_reasoning_streaming is core.extract_reasoning_streaming


@pytest.mark.parametrize("alias", ["deepseek_r1", "deepseek_v3", "hy_v3"])
@pytest.mark.parametrize("case", ["registered", "replaced", "absent", "disabled"])
def test_preserve_owners_and_switch(registry, monkeypatch, alias, case):
    if case == "registered":
        registry.get_reasoning_parser(alias)
    elif case == "replaced":
        registry.lazy_parsers[alias] = ("other.parser", "OtherParser")
    elif case == "absent":
        del registry.lazy_parsers[alias]
    else:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    before = (dict(registry.reasoning_parsers), dict(registry.lazy_parsers))
    install(alias)
    assert (registry.reasoning_parsers, registry.lazy_parsers) == before


@pytest.mark.parametrize("key", ["thinking", "enable_thinking"])
def test_v3_counter_follows_core_delegate(registry, key, monkeypatch):
    install("deepseek_v3")
    cls = registry.get_reasoning_parser("deepseek_v3")
    ids = (20, 21, 11, 22, 10, 23, 11)
    parser = cls(Tokenizer(), chat_template_kwargs={key: True})
    parser.set_prompt_token_ids([18, 10, 12])
    assert [parser.count_reasoning_tokens(ids[:i]) for i in range(8)] == [
        0, 1, 2, 2, 2, 2, 3, 3,
    ]
    assert parser.extract_reasoning("reason</think>answer", None) == ("reason", "answer")
    parser.set_prompt_token_ids([10, 11])
    assert parser.count_reasoning_tokens(ids) == 1
    identity = cls(Tokenizer(), chat_template_kwargs={key: False})
    identity.set_prompt_token_ids([10])
    assert identity.count_reasoning_tokens(ids) == 0
    assert identity.extract_reasoning("answer", None) == (None, "answer")
    parser.set_prompt_token_ids([10])
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert parser.count_reasoning_tokens(ids) == 1


@pytest.mark.parametrize(("suffix", "start", "end"), [(":opensource", 30, 31), ("", 10, 11)])
@pytest.mark.parametrize("kwargs", [
    {"reasoning_effort": "high"},
    {"reasoning_effort": "no_think", "chat_template_kwargs": {"reasoning_effort": "high"}},
])
def test_hy_v3_high_counts_only_generated_reasoning(registry, suffix, start, end, kwargs):
    install("hy_v3")
    parser = registry.get_reasoning_parser("hy_v3")(Tokenizer(suffix), **kwargs)
    assert (parser.start_token_id, parser.end_token_id) == (start, end)
    ids = (20,) * 41 + (end, 21)
    assert parser.count_reasoning_tokens(ids) == 0
    parser.set_prompt_token_ids([18, start])
    assert [parser.count_reasoning_tokens(ids[:n]) for n in (0, 1, 40, 41, 42, 43)] == [
        0, 1, 40, 41, 41, 41,
    ]
    assert parser.count_reasoning_tokens([start, *ids]) == 41
    output = f"reason</think{suffix}>answer"
    assert parser.extract_reasoning(output, None) == ("reason", "answer")
    delta = parser.extract_reasoning_streaming("", output, output, (), ids, ids)
    assert (delta.reasoning, delta.content) == ("reason", "answer")
    parser.set_prompt_token_ids([start, end])
    assert parser.count_reasoning_tokens(ids) == 0


@pytest.mark.parametrize("kwargs", [
    {},
    {"reasoning_effort": "no_think"},
    {"reasoning_effort": "high", "chat_template_kwargs": {"reasoning_effort": "no_think"}},
])
def test_hy_v3_identity_keeps_content_and_zero_usage(registry, kwargs):
    install("hy_v3")
    parser = registry.get_reasoning_parser("hy_v3")(Tokenizer(":opensource"), **kwargs)
    parser.set_prompt_token_ids([18, 30, 31])
    assert parser.count_reasoning_tokens((20, 21)) == 0
    assert parser.extract_reasoning("answer", None) == (None, "answer")
    delta = parser.extract_reasoning_streaming("", "answer", "answer", (), (20,), (20,))
    assert (delta.reasoning, delta.content) == (None, "answer")
    # A stray open marker must not switch Core's identity parser into high mode.
    parser.set_prompt_token_ids([18, 30])
    assert parser.count_reasoning_tokens((20, 21)) == 0


def test_hy_v3_disabled_after_registration_uses_core_count(registry, monkeypatch):
    install("hy_v3")
    parser = registry.get_reasoning_parser("hy_v3")(Tokenizer(":opensource"), reasoning_effort="high")
    parser.set_prompt_token_ids([30])
    assert parser.count_reasoning_tokens((20, 31)) == 1
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert parser.count_reasoning_tokens((20, 31)) == 0
    assert parser.count_reasoning_tokens((30, 20, 31)) == 1


@pytest.mark.parametrize("prompt", [[10], [18, 10, 12, 13], [10, 11, 20, 10, 12]])
def test_count_cumulative_generated_ids_only(prompt):
    parser = PromptReasoningParser(Tokenizer())
    parser.set_prompt_token_ids(prompt)
    ids = (20, 21, 22, 11, 23)
    assert [parser.count_reasoning_tokens(ids[:n]) for n in range(6)] == [0, 1, 2, 3, 3, 3]
    assert parser.count_reasoning_tokens((11, 23)) == 0
    assert parser.count_reasoning_tokens((10, *ids)) == 3
    assert parser.count_reasoning_tokens((10, 20, 10, 21, 11, 22, 11, 23)) == 3
    assert PromptReasoningParser(Tokenizer()).count_reasoning_tokens(ids) == 0


@pytest.mark.parametrize("prompt", [[], [10, 20], [10, 11, 12], [10, 20, 11, 21], [11]])
def test_reset_prompt_between_requests(prompt):
    parser = PromptReasoningParser(Tokenizer())
    parser.set_prompt_token_ids([10, 12])
    parser.set_prompt_token_ids(prompt)
    assert parser.count_reasoning_tokens([20, 21, 11, 22]) == 0
    assert parser.count_reasoning_tokens([10, 20, 21, 11, 22]) == 2


def test_upstream_counter_takes_precedence(monkeypatch):
    parser = PromptReasoningParser(Tokenizer())
    parser.set_prompt_token_ids([10])
    monkeypatch.setattr(DeepSeekR1ReasoningParser, "count_reasoning_tokens", lambda self, ids: 2)
    assert parser.count_reasoning_tokens([20, 21, 22, 11]) == 2


@pytest.mark.parametrize("alias", ["deepseek_r1", "step5"])
@pytest.mark.parametrize(("tokens", "counts"), [
    ((20, 21, 11, 22, 10, 23, 11), [1, 2, 2, 2, 2, 3, 3]),
    ((20, 10, 21, 11, 22, 11, 23, 10, 24), [1, 1, 2, 2, 3, 3, 3, 3, 4]),
    ((10, 20, 11, 21, 10, 22, 11), [0, 1, 1, 1, 1, 2, 2]),
    ((11, 20, 11, 10, 21, 22), [0, 0, 0, 0, 1, 2]),
])
def test_prompt_and_generated_spans_accumulate(registry, alias, tokens, counts):
    install(alias)
    cls = registry.get_reasoning_parser(alias)
    assert cls is PromptReasoningParser
    parser = cls(Tokenizer())
    parser.set_prompt_token_ids([10, 12])
    assert [parser.count_reasoning_tokens(tokens[:i])
            for i in range(1, len(tokens) + 1)] == counts
    fresh = cls(Tokenizer())
    fresh.set_prompt_token_ids([10])
    assert fresh.count_reasoning_tokens(list(tokens)) == counts[-1]
