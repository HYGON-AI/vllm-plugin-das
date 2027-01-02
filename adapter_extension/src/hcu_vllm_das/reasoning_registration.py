# SPDX-License-Identifier: Apache-2.0
"""Register prompt-aware usage counters only for unclaimed Core parsers."""

_R1 = (
    "vllm.reasoning.deepseek_r1_reasoning_parser",
    "DeepSeekR1ReasoningParser",
)
_PARSERS = {
    "deepseek_r1": (_R1, "PromptReasoningParser"),
    "deepseek_v3": (
        ("vllm.reasoning.deepseek_v3_reasoning_parser", "DeepSeekV3ReasoningParser"),
        "PromptDeepSeekV3ReasoningParser",
    ),
    "step5": (_R1, "PromptReasoningParser"),
    "hy_v3": (
        ("vllm.reasoning.hy_v3_reasoning_parser", "HYV3ReasoningParser"),
        "PromptHYV3ReasoningParser",
    ),
}


def install(alias):
    from hcu_adapter.infra import post_import

    # Usage accounting must follow the selected parser in both kernel modes.
    if alias not in _PARSERS:
        return
    stock, counter = _PARSERS[alias]

    def bind(module):
        parsers = module.ReasoningParserManager
        if (alias in parsers.reasoning_parsers
                or parsers.lazy_parsers.get(alias) != stock):
            return
        parsers.register_lazy_module(
            alias, "hcu_vllm_das.prompt_reasoning", counter
        )

    post_import.on_module_loaded("vllm.reasoning", bind)
