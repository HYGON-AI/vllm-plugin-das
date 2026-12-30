# SPDX-License-Identifier: Apache-2.0
"""Register a prompt-aware usage counter only for unclaimed Core R1 aliases."""

_STOCK = (
    "vllm.reasoning.deepseek_r1_reasoning_parser",
    "DeepSeekR1ReasoningParser",
)


def install(alias):
    from hcu_adapter.infra import hcu_env, post_import

    if not hcu_env.vllm_custom_ops_allowed():
        return

    def bind(module):
        parsers = module.ReasoningParserManager
        if (alias in parsers.reasoning_parsers
                or parsers.lazy_parsers.get(alias) != _STOCK):
            return
        parsers.register_lazy_module(
            alias, "hcu_vllm_das.prompt_reasoning", "PromptReasoningParser"
        )

    post_import.on_module_loaded("vllm.reasoning", bind)
