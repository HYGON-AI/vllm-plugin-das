# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for a rendered prompt that leaves R1 reasoning open."""

import pytest

from vllm.reasoning import ReasoningParserManager, register_lazy_reasoning_parsers
from vllm.reasoning.deepseek_r1_reasoning_parser import DeepSeekR1ReasoningParser

from hcu_vllm_das.prompt_reasoning import PromptReasoningParser
from hcu_vllm_das.reasoning_registration import install


class Tokenizer:
    def get_vocab(self):
        return {"<think>": 10, "</think>": 11}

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


def test_stock_registration_only(registry):
    other = registry.lazy_parsers["step5"]
    assert registry.lazy_parsers["deepseek_r1"] == (
        "vllm.reasoning.deepseek_r1_reasoning_parser", "DeepSeekR1ReasoningParser"
    )
    install("deepseek_r1")
    install("deepseek_r1")
    cls = registry.get_reasoning_parser("deepseek_r1")
    assert cls is PromptReasoningParser
    assert registry.lazy_parsers["step5"] == other
    assert cls.extract_reasoning is DeepSeekR1ReasoningParser.extract_reasoning
    assert cls.extract_reasoning_streaming is DeepSeekR1ReasoningParser.extract_reasoning_streaming


@pytest.mark.parametrize("case", ["registered", "replaced", "absent", "disabled"])
def test_preserve_owners_and_switch(registry, monkeypatch, case):
    if case == "registered":
        registry.get_reasoning_parser("deepseek_r1")
    elif case == "replaced":
        registry.lazy_parsers["deepseek_r1"] = registry.lazy_parsers["deepseek_v3"]
    elif case == "absent":
        del registry.lazy_parsers["deepseek_r1"]
    else:
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    before = (dict(registry.reasoning_parsers), dict(registry.lazy_parsers))
    install("deepseek_r1")
    assert (registry.reasoning_parsers, registry.lazy_parsers) == before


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
