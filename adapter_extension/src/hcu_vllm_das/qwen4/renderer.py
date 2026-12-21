# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from pathlib import Path
import json, time, hashlib, threading
from concurrent.futures import ThreadPoolExecutor
from ._front_evidence import WORKERS, FAST, state as _state

from vllm.exceptions import VLLMValidationError
from vllm.renderers.chat_utils import parse_chat_messages, parse_chat_messages_async
from vllm.utils.async_utils import make_async

from vllm.renderers import base as _renderer_base

# vLLM 0.33 predates the shared renderer constant. Keep the same native
# chat-encoder keyword ownership when running on either supported release.
SERVER_OWNED_CHAT_TEMPLATE_KWARGS = getattr(
    _renderer_base, "SERVER_OWNED_CHAT_TEMPLATE_KWARGS",
    frozenset({"tokenize", "padding", "max_length", "tokenizer_kwargs"}),
)
from vllm.renderers import hf as _hf_renderer

# These HF-compatible tokenization methods still live on BaseRenderer in
# vLLM 0.33, before their extraction into BaseHfRenderer.
BaseHfRenderer = getattr(
    _hf_renderer, "BaseHfRenderer", _renderer_base.BaseRenderer,
)
from vllm.renderers.inputs.preprocess import parse_dec_only_prompt


class Qwen4Renderer(BaseHfRenderer):
    _server_owned_chat_template_kwargs = SERVER_OWNED_CHAT_TEMPLATE_KWARGS

    def __init__(self, config, tokenizer):
        self._long_text_ids = None
        if os.getenv("HCU_QWEN4_LONG_COMPLETION_IDS") == "1":
            from ._long_text_ids import make_plan
            self._long_text_ids = make_plan(tokenizer, BaseHfRenderer._tokenize_prompt)
        super().__init__(config, tokenizer)
        self._render_async = make_async(self._render, executor=self._executor)

        self._ht_join=None
        if (os.getenv('DAS_QWEN4_HT_FRONT_JOIN')=='1' and getattr(config,'parallel_config',None) is not None
            and config.parallel_config.data_parallel_size==2 and config.parallel_config.tensor_parallel_size==1
            and config.parallel_config.enable_expert_parallel and config.parallel_config.all2all_backend=='deepep_high_throughput'):
            from .ct_ht_front_join import FrontJoin
            from ._front_evidence import span
            self._ht_join=FrontJoin(span)
            span('join_enabled',cap='renderer_worker_count',deadline_ms=75)
        self._setup_long_worker_comparison()

    def _setup_long_worker_comparison(self):
        # Dedicated, bounded CPU pools for long texts. No input IDs stored,
        # no reuse across requests. Non-targets retain the original executor.
        self._normal_encode_async = self._tokenize_prompt_async
        self._long_encode = {}
        for worker_count in sorted(set(WORKERS.values())):
            executor = ThreadPoolExecutor(max_workers=worker_count,
                thread_name_prefix='q4full%d' % worker_count)
            self._resources.callback(executor.shutdown, wait=False)
            self._long_encode[worker_count] = make_async(self._encode_and_attest, executor=executor)
        self._tokenize_prompt_async = self._select_full_request

    async def _select_full_request(self, prompt, params):
        stage, enabled, _ = _state()
        if (stage == 'init' or self._long_text_ids is None or params.return_token_offsets
                or type(prompt.get('prompt')) is not str or len(prompt['prompt']) < 4096
                or prompt.get('multi_modal_data') or prompt.get('multi_modal_uuids')):
            return await self._normal_encode_async(prompt, params)
        count=WORKERS[stage.split('-')[0]]
        if self._ht_join is not None and count>=2:
            return await self._ht_join.submit(self._long_encode[count],count,prompt,params,stage,count,time.perf_counter_ns())
        return await self._long_encode[count](prompt,params,stage,count,time.perf_counter_ns())

    def _encode_and_attest(self, prompt, params, stage, workers, submitted):
        from ._front_evidence import log, row_key
        assert threading.current_thread().name.startswith('q4full%d_' % workers)
        enabled=stage.split('-')[0] in FAST
        mode = 'candidate' if enabled else 'control'
        wall = time.perf_counter_ns()
        hit = False
        plan = self._long_text_ids
        ids = None
        if (mode == "candidate" and plan is not None and not params.return_token_offsets
                and not prompt.get("multi_modal_data") and not prompt.get("multi_modal_uuids")):
            ids = plan.get(self.get_tokenizer(), prompt["prompt"], params.get_encode_kwargs())
        if ids is not None:
            out = self._build_tokens_prompt(ids, prompt)
            hit = True
        else:
            out = super()._tokenize_prompt(prompt, params)
        done = time.perf_counter_ns()
        if len(out['prompt_token_ids']) in (61440,52224):
            if stage == 'probe':
                assert hit and out == super()._tokenize_prompt(prompt, params), 'renderer native mismatch'
            original=prompt['prompt'].encode('utf8', errors='strict')
            assert out.get('prompt')==prompt['prompt']
            log(stage,'render',start=wall,done=done,tokens=len(out['prompt_token_ids']),
                submitted=submitted,thread=threading.get_native_id(),workers=workers,
                full_utf8_sha256=hashlib.sha256(original).hexdigest(),full_bytes=len(original),
                verified=(stage=='probe'), fast=hit,key=row_key(out['prompt_token_ids']))
        return out

    def validate_request_chat_template(self):
        raise VLLMValidationError("Qwen4 uses its native chat encoder.")

    def _render(self, conversation, params):
        kwargs = params.get_apply_chat_template_kwargs()
        kwargs.pop("chat_template", None)
        kwargs["tokenize"] = True
        try:
            ids = self.get_tokenizer().apply_chat_template(conversation, **kwargs)
        except (TypeError, ValueError) as exc:
            raise VLLMValidationError(str(exc)) from exc
        return parse_dec_only_prompt(ids)

    def render_messages(self, messages, params):
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        prompt = self._render(conversation, params)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        return conversation, prompt

    async def render_messages_async(self, messages, params):
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        prompt = await self._render_async(conversation, params)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        return conversation, prompt
