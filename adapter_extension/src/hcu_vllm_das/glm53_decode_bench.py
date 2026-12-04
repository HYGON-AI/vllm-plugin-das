# SPDX-License-Identifier: Apache-2.0
"""Task-only fake prefill with an explicit prefix match percentage."""

from types import SimpleNamespace

from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import DecodeBenchConnector


class Glm53DecodeBenchConnector(DecodeBenchConnector):
    """Use vLLM's native dummy KV fill, with an exact cached-token budget."""

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        transfer = vllm_config.kv_transfer_config
        percent = transfer.get_from_extra_config("prefix_percent", 95)
        if type(percent) is not int or not 0 <= percent <= 100:
            raise ValueError("prefix_percent must be an integer from 0 to 100")
        min_prompt = transfer.get_from_extra_config("min_prompt_tokens", 0)
        if type(min_prompt) is not int or min_prompt < 0:
            raise ValueError("min_prompt_tokens must be a nonnegative integer")
        scheduler = self.connector_scheduler
        self._computed_before_fill: dict[str, int] = {}
        if scheduler is None:
            return
        available_tokens = scheduler.get_num_new_matched_tokens
        allocate = scheduler.update_state_after_alloc
        computed_before_fill = self._computed_before_fill

        def match_prefix(request, num_computed_tokens):
            if request.num_prompt_tokens < min_prompt:
                return 0, False
            available, is_async = available_tokens(request, num_computed_tokens)
            remaining = request.num_prompt_tokens * percent // 100 - num_computed_tokens
            matches = min(available, max(0, remaining))
            if matches:
                computed_before_fill[request.request_id] = num_computed_tokens
            return matches, is_async

        def allocate_prefix(request, blocks, num_external_tokens):
            computed = computed_before_fill.pop(request.request_id, None)
            if not num_external_tokens:
                return allocate(request, blocks, num_external_tokens)
            if computed is None:
                raise RuntimeError("Missing GLM53 fake-prefill prefix allocation")
            # The stock allocator treats num_tokens - 1 as the end of the
            # external prefix. Give it the allocated prefix's actual extent.
            prefix = SimpleNamespace(
                request_id=request.request_id,
                num_tokens=computed + num_external_tokens + 1,
            )
            return allocate(prefix, blocks, num_external_tokens)

        scheduler.get_num_new_matched_tokens = match_prefix
        scheduler.update_state_after_alloc = allocate_prefix

    def request_finished(self, request, block_ids):
        self._computed_before_fill.pop(request.request_id, None)
        return super().request_finished(request, block_ids)

    def request_finished_all_groups(self, request, block_ids):
        self._computed_before_fill.pop(request.request_id, None)
        return super().request_finished_all_groups(request, block_ids)
