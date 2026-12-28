# SPDX-License-Identifier: Apache-2.0
"""Drain only unused cached allocations before first sampler kernel loads."""
import os
_OWNER = "das-hcu-hyv4-flash-pcp4-drain-profile"
_ENV = "HCU_HY4_FLASH_PCP4_PROFILE_DRAIN"
_registration = None
_pid = None
_failure = None


def _enabled():
    return os.environ.get(_ENV) == "1"


def _local_token_bound(global_tokens, max_reqs, pcp_size):
    # Mirrors hcu_vllm_das.dsv41.profile_worker.local_token_bound.
    return min(
        global_tokens,
        (global_tokens + pcp_size - 1) // pcp_size + 2 * max_reqs,
    )


def _profile_tokens(cfg):
    scheduler = cfg.scheduler_config
    return _local_token_bound(
        scheduler.max_num_batched_tokens,
        scheduler.max_num_seqs,
        cfg.parallel_config.prefill_context_parallel_size,
    )


def matches(cfg):
    if not _enabled():
        return False
    try:
        model, parallel, scheduler = (
            cfg.model_config, cfg.parallel_config, cfg.scheduler_config
        )
        return (
            cfg.use_v2_model_runner
            and model.hf_text_config.model_type == "hy_v4_flash"
            and parallel.tensor_parallel_size == 1
            and parallel.data_parallel_size == 1
            and parallel.pipeline_parallel_size == 1
            and parallel.prefill_context_parallel_size == 4
            and parallel.decode_context_parallel_size == 1
            and scheduler.max_num_seqs == 16
            and scheduler.max_num_batched_tokens == 40832
            and scheduler.max_num_scheduled_tokens == 40832
            and _profile_tokens(cfg) == 10240
        )
    except (AttributeError, TypeError, ValueError):
        return False


def _drain_sampler(self, hidden_states):
    import torch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    device = hidden_states.device
    torch.cuda.synchronize(device)
    before = torch.cuda.mem_get_info(device)[0]
    with torch.cuda.device(device):
        torch.cuda.empty_cache()
    print("HY4 sampler profile free bytes", before, torch.cuda.mem_get_info(device)[0], flush=True)
    return GPUModelRunner._dummy_sampler_run(self, hidden_states)


def create(cfg, device):
    from types import MethodType
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    if not matches(cfg):
        raise ValueError("Unsupported HY4 runner profile")
    runner = GPUModelRunner(cfg, device)
    if runner._dummy_sampler_run.__func__ is not GPUModelRunner._dummy_sampler_run:
        raise RuntimeError("HY4 warmup already overridden")
    runner._dummy_sampler_run = MethodType(_drain_sampler, runner)
    return runner


def install():
    global _registration, _pid, _failure
    if _failure is not None:
        raise RuntimeError(_failure)
    if _registration is not None:
        return
    if not _enabled():
        return
    from hcu_adapter.bridges.vllm_model_runner import register_model_runner_factory
    try:
        _registration = register_model_runner_factory(
            _OWNER, matches=matches, create=create
        )
        _pid = os.getpid()
    except BaseException as error:
        _failure = (
            "Flash PCP4 local-profile runner publication failed; "
            "restart the worker"
        )
        raise RuntimeError(_failure) from error
