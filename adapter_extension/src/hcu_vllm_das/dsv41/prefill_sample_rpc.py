# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Startup backports for the qualified vLLM 0.33 DSV4.1 PCP8 paths."""

import functools
import hashlib
import inspect
import logging
import os
import textwrap
from array import array
from copy import copy

RANK_LOCAL_PROJ_ENV = "VLLM_HCU_DSV41_RANK_LOCAL_DSPARK_PROJ"
UVA_BATCH_WRITE_ENV = "VLLM_HCU_DSV41_UVA_BATCH_TOKEN_WRITE"

_LOG = logging.getLogger(f"vllm.{__name__}")
_installed = {}
_MISSING = object()


class _IncompatibleCore(ValueError):
    pass


# Verify the audited vLLM 0.33 target methods before patching.
def _audited_source(method, signature, sha256):
    if not inspect.isfunction(method) or inspect.unwrap(method) is not method:
        raise _IncompatibleCore("expected a native Python method")
    actual = inspect.signature(method, follow_wrapped=False)
    actual = actual.replace(
        parameters=[p.replace(annotation=p.empty) for p in actual.parameters.values()],
        return_annotation=actual.empty,
    )
    if str(actual) != signature:
        raise _IncompatibleCore(f"{method.__qualname__} signature changed")
    lines, first_line = inspect.getsourcelines(method)
    source = textwrap.dedent("".join(lines))
    if hashlib.sha256(source.encode()).hexdigest() != sha256:
        raise _IncompatibleCore(f"{method.__qualname__} source changed")
    return source, first_line


# Keep Core's sampling, state updates, async output, and draft bookkeeping in
# the installed method.
_SAMPLE_RESTORE = """\
    draft_hidden_states = hidden_states
    if self.pcp_manager is not None:
        hidden_states, aux_hidden_states, input_batch = (
            self.pcp_manager.restore_for_sampling(hidden_states, aux_hidden_states)
        )

    sampler_output, num_sampled, num_rejected = self.sample(
        hidden_states, input_batch, grammar_output
    )
"""
_COMPACT_SAMPLE_RESTORE = """\
    draft_hidden_states = hidden_states
    project_pcp_context = None
    sample_batch = input_batch
    if self.pcp_manager is not None:
        input_batch = self.pcp_manager.global_batch
        if (
            num_spec_tokens == 0
            and aux_hidden_states
            and self.pp_handler is None
            and self.batch_sharder is None
            and self.pcp_manager._hidden_restore_idx is not None
            and input_batch.num_reqs > 0
            and input_batch.num_draft_tokens == 0
            and input_batch.is_prefilling_np[:input_batch.num_reqs].all()
            and input_batch.logits_indices.numel() > 0
        ):
            prompt = self.prompt_logprobs_worker
            assert prompt is not None
            get_projector = getattr(
                getattr(self.speculator, "model", None),
                "get_pcp_context_projector",
                None,
            )
            if (
                callable(get_projector)
                and not prompt.uses_prompt_logprobs[input_batch.idx_mapping_np].any()
                and not any(
                    req_id in prompt.token_id_scores for req_id in input_batch.req_ids
                )
            ):
                project_pcp_context = get_projector(self.vllm_config)
        if project_pcp_context is None:
            hidden_states, aux_hidden_states, input_batch = (
                self.pcp_manager.restore_for_sampling(hidden_states, aux_hidden_states)
            )
            sample_batch = input_batch
        else:
            hidden_states = self.pcp_manager.restore_sampled_hidden_states(
                hidden_states, input_batch.logits_indices
            )
            # Compact sampled hidden states and matching token metadata for sample().
            sample_batch = replace(
                input_batch,
                logits_indices=torch.arange(
                    hidden_states.shape[0], device=hidden_states.device
                ),
                positions=input_batch.positions[input_batch.logits_indices],
                input_ids=input_batch.input_ids[input_batch.logits_indices],
            )

    sampler_output, num_sampled, num_rejected = self.sample(
        hidden_states, sample_batch, grammar_output
    )
"""
_DRAFT_HIDDEN_STATES = """\
        spec_hidden_states = get_drafter_hidden_states(
            self.model, draft_hidden_states
        )
"""
_PROJECTED_DRAFT_HIDDEN_STATES = """\
        if project_pcp_context is None:
            spec_hidden_states = get_drafter_hidden_states(
                self.model, draft_hidden_states
            )
"""
_DRAFT_WORKSPACE = """\
        with use_workspace_lane(self._draft_workspace_lane):
            draft_tokens = self.speculator.propose(
"""
_PROJECTED_DRAFT_WORKSPACE = """\
        with use_workspace_lane(self._draft_workspace_lane):
            if project_pcp_context is not None:
                assert self.pcp_manager is not None and aux_hidden_states
                local_context = project_pcp_context(aux_hidden_states).contiguous()
                bounded_context = getattr(
                    self.pcp_manager.restore_for_sampling, "_hcu_bounded_draft_context", None
                )
                aux_hidden_states = (
                    bounded_context(local_context, input_batch.num_tokens)
                    if bounded_context is not None else None
                )
                # On K=0 the bounded store consumes the projected auxiliary
                # rows directly. Otherwise DFlash needs the full context.
                spec_hidden_states = (
                    local_context if aux_hidden_states is not None
                    else self.pcp_manager.restore_hidden_states(local_context)
                )
            draft_tokens = self.speculator.propose(
"""


def _build_rank_local_sampler(original):
    native = inspect.unwrap(original)
    source, first_line = _audited_source(
        native,
        "(self, grammar_output)",
        "e3e53dc1dfad7a67f3eac75f934d2366fad4d433dc3ccc7e265da4ba024503bf",
    )
    for old, new in (
        (_SAMPLE_RESTORE, _COMPACT_SAMPLE_RESTORE),
        (_DRAFT_HIDDEN_STATES, _PROJECTED_DRAFT_HIDDEN_STATES),
        (_DRAFT_WORKSPACE, _PROJECTED_DRAFT_WORKSPACE),
    ):
        if source.count(old) != 1:
            raise _IncompatibleCore("GPUModelRunner.sample_tokens patch location changed")
        source = source.replace(old, new, 1)
    namespace = {}
    code = compile(
        "\n" * (first_line - 1) + source,
        native.__code__.co_filename,
        "exec",
        dont_inherit=True,
    )
    exec(code, native.__globals__, namespace)
    replacement = namespace[native.__name__]

    # The rebuilt source reproduces inference_mode and step_eplb_after.
    # Preserve their wrapper chain and reject extra or substituted wrappers.
    before, after = original, replacement
    for _ in range(2):
        if (
            not inspect.isfunction(before)
            or not inspect.isfunction(after)
            or before.__code__ is not after.__code__
            or not hasattr(before, "__wrapped__")
            or not hasattr(after, "__wrapped__")
        ):
            raise _IncompatibleCore("GPUModelRunner.sample_tokens decorators changed")
        after.__qualname__ = before.__qualname__
        before, after = before.__wrapped__, after.__wrapped__
    if before is not native or hasattr(after, "__wrapped__"):
        raise _IncompatibleCore("GPUModelRunner.sample_tokens decorators changed")
    after.__qualname__ = native.__qualname__
    return replacement


def _build_compact_restore(pcp_module):
    def restore_sampled_hidden_states(self, hidden_states, logits_indices):
        assert self._hidden_restore_idx is not None
        rows_per_rank = hidden_states.shape[0]
        source = self._hidden_restore_idx[logits_indices]
        local = hidden_states.index_select(0, source % rows_per_rank)
        gathered = pcp_module.get_pcp_group().all_gather(local, dim=0)
        # Only the canonical owner's contribution is read for each logit.
        owner = source // rows_per_rank
        column = pcp_module.torch.arange(source.numel(), device=source.device)
        return gathered[owner * source.numel() + column]

    return restore_sampled_hidden_states


def _install_rank_local_projection():
    from vllm.v1.worker.gpu import pcp_manager
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    manager = pcp_manager.PCPManager
    sample_target = (GPUModelRunner, "sample_tokens")
    restore_target = (manager, "restore_sampled_hidden_states")
    original = inspect.getattr_static(*sample_target)
    restore = inspect.getattr_static(*restore_target, _MISSING)
    if original is _installed.get(sample_target):
        if restore is not _installed[restore_target]:
            raise _IncompatibleCore("installed PCP compact restore was replaced")
        return
    if restore is not _MISSING:
        raise _IncompatibleCore("PCPManager.restore_sampled_hidden_states already exists")

    _audited_source(
        manager.restore_hidden_states,
        "(self, hidden_states)",
        "9fa011fc72167adffa798cdbac7a400e4d1f39edc207021046c4cae98a168a07",
    )
    _audited_source(
        manager.restore_for_sampling,
        "(self, hidden_states, aux_hidden_states)",
        "7395d1391deaee8f3c1f8fa4f34641d081958e19a2d40c81e2b7fb762597478d",
    )
    _audited_source(
        manager.global_batch.fget,
        "(self)",
        "4d35f8e45e8392ea278bbdb074d6801aefdb74ffcd44a465203b314772126085",
    )
    sample = _build_rank_local_sampler(original)
    restore = _build_compact_restore(pcp_manager)
    manager.restore_sampled_hidden_states = restore
    GPUModelRunner.sample_tokens = sample
    _installed[restore_target] = restore
    _installed[sample_target] = sample
    _LOG.info("Installed PCP8 rank-local DSpark projection")


class _Int32PromptList:
    """Sender-only reducer. An unpatched receiver reconstructs a Python list."""

    def __init__(self, ids):
        self.ids = ids

    def __reduce__(self):
        return list, (self.ids,)


def _pack_long_prompt_for_rpc(config, output):
    if not output.scheduled_new_reqs:
        return output
    parallel = config.parallel_config
    if (
        not config.use_v2_model_runner
        or config.scheduler_config.async_scheduling
        or config.kv_transfer_config is not None
        or config.ec_transfer_config is not None
        or not config.model_config.enforce_eager
        or config.model_config.quantization != "hcu_dsv41_ct_w4a8"
        or config.speculative_config is None
        or config.speculative_config.method != "dspark"
        or parallel.prefill_context_parallel_size != 8
        or parallel.data_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.tensor_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
    ):
        return output

    rows = None
    for index, request in enumerate(output.scheduled_new_reqs):
        # The scheduler may already have packed this request and linked its
        # prefix to other rows. Preserve its custom reducer for the real RPC.
        if type(request).__reduce_ex__ is not object.__reduce_ex__:
            continue
        prompt, prefill = request.prompt_token_ids, request.prefill_token_ids
        if (
            type(prompt) is not list
            or type(prefill) is not list
            or len(prompt) < 8192
            or request.prompt_embeds is not None
            or request.prompt_is_token_ids is not None
            or request.mm_features
            or request.pooling_params is not None
            or prompt is prefill
            or prompt != prefill
        ):
            continue
        try:
            packed = array("i", prompt)
        except (OverflowError, TypeError):
            continue
        if packed.itemsize != 4:
            continue
        if rows is None:
            rows = output.scheduled_new_reqs.copy()
        wire_request = copy(request)
        # The reducers share the buffer on the wire and restore distinct lists.
        wire_request.prompt_token_ids = _Int32PromptList(packed)
        wire_request.prefill_token_ids = _Int32PromptList(packed)
        rows[index] = wire_request
    if rows is None:
        return output
    wire_output = copy(output)
    wire_output.scheduled_new_reqs = rows
    return wire_output


def _install_long_prompt_packing():
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    target = (MultiprocExecutor, "execute_model")
    original = inspect.getattr_static(*target)
    if original is _installed.get(target):
        return
    _audited_source(
        original,
        "(self, scheduler_output, non_block=False)",
        "5a3258effe74c635bd2fe32ac14b999aa75a5264363f867bee3a89ff573f3f4e",
    )

    @functools.wraps(original)
    def execute_model(self, scheduler_output, non_block=False):
        wire_output = _pack_long_prompt_for_rpc(self.vllm_config, scheduler_output)
        return original(self, wire_output, non_block=non_block)

    MultiprocExecutor.execute_model = execute_model
    _installed[target] = execute_model
    _LOG.info("Installed DSV4.1 gated int32 prompt RPC packing")


def _try_install(env, installer):
    if os.getenv(env, "1") != "1":
        return False
    try:
        installer()
    except (AttributeError, ImportError, OSError, SyntaxError, TypeError, ValueError) as exc:
        _LOG.warning("Skipping %s for incompatible vLLM Core: %s", env, exc)
        return False
    return True


def install_rank_local_projection():
    """V4 can select the audited sampler without enabling V4.1 RPC packing."""
    return _try_install(RANK_LOCAL_PROJ_ENV, _install_rank_local_projection)


def install(*, defer_projection=False):
    """Install independently under the PCP extension's startup lock."""
    if not defer_projection:
        install_rank_local_projection()
    _try_install(UVA_BATCH_WRITE_ENV, _install_long_prompt_packing)
