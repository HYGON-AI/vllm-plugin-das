# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 integration for the pinned native vLLM preload command."""

from copy import copy
from functools import wraps
from multiprocessing import current_process
import os
from pathlib import Path
import sys

_native_cli = None


def is_native_preload_parent():
    return (sys.argv[1:2] == ["preload"] and Path(sys.argv[0]).name == "vllm"
            and current_process().name == "MainProcess")


def _resolve_load_format(args):
    if args.load_format != "auto" or args.config_format not in ("auto", "hf"):
        return args.load_format

    from vllm.transformers_utils.repo_utils import get_hf_file_to_dict
    from vllm.transformers_utils.utils import maybe_model_redirect

    from .quantization.glm53_preload import LOAD_FORMAT, METHOD, validate_format

    # Use the weight repository itself to identify its checkpoint layout.
    model = maybe_model_redirect(args.model)
    config = get_hf_file_to_dict("config.json", model, revision=args.revision)
    if not isinstance(config, dict) or config.get("model_type") != "glm5_next":
        return args.load_format
    quant = config.get("quantization_config")
    if not isinstance(quant, dict) or quant.get("quant_method") != METHOD:
        return args.load_format
    validate_format(quant)
    return LOAD_FORMAT


def _load_preload_plugins(load_format):
    from vllm.plugins import load_general_plugins

    from .glm53_preload_activation import register_preload_provider
    from .quantization.glm53_preload import PRELOAD_FORMATS

    load_general_plugins()
    if load_format in PRELOAD_FORMATS:
        register_preload_provider()


def _run_with_plugins(global_rank, local_rank, vllm_config, *args, **kwargs):
    from vllm.model_executor.model_loader.weight_cache import daemon

    _load_preload_plugins(vllm_config.load_config.load_format)
    return daemon._run_daemon(global_rank, local_rank, vllm_config, *args, **kwargs)


def _run_pcp8_with_plugins(global_rank, local_rank, vllm_config, *args, **kwargs):
    from dataclasses import replace

    from vllm.model_executor.model_loader.weight_cache import daemon

    from vllm.distributed import get_dp_group, get_ep_group, get_pcp_group
    from vllm.logger import init_logger

    _load_preload_plugins(vllm_config.load_config.load_format)
    logger = init_logger(__name__)

    class Glm53PCP8Producer(daemon.WeightCacheDaemon):
        """Load EP shards on DP8 and publish them to the matching PCP8 GPUs."""

        def get_model(self):
            config = self.vllm_config
            parallel = config.parallel_config
            architectures = config.model_config.hf_config.architectures or ()
            if (
                "Glm5NextForConditionalGeneration" not in architectures
                or self.tp_size != 1 or self.pp_size != 1 or self.dp_size != 8
                or parallel.prefill_context_parallel_size != 1
                or parallel.decode_context_parallel_size != 1
                or not parallel.enable_expert_parallel
                or parallel.enable_eplb
                or self.global_rank != self.local_rank
                or get_pcp_group().world_size != 1
                or get_dp_group().world_size != 8
                or get_dp_group().rank_in_group != self.global_rank
                or get_ep_group().world_size != 8
                or get_ep_group().rank_in_group != self.global_rank
                or (self.cache_key.dp_size, self.cache_key.dp_rank) != (8, self.global_rank)
            ):
                raise RuntimeError("GLM-5.3 PCP8 preload requires colocated TP1/DP8/EP8")
            # DP8 and PCP8 select the same expert shard on each local GPU.
            # The stock IPC consumer connects by device UUID and fingerprints DP1.
            model = super().get_model()
            self.cache_key = replace(self.cache_key, dp_size=1, dp_rank=0)
            logger.info(
                "GLM53_PCP8_EXPORT role=%s gpu=%d ep_rank=%d key_dp=1:0",
                self.role, self.local_rank, self.global_rank,
            )
            return model

    original = daemon.WeightCacheDaemon
    daemon.WeightCacheDaemon = Glm53PCP8Producer
    try:
        return daemon._run_daemon(global_rank, local_rank, vllm_config, *args, **kwargs)
    finally:
        daemon.WeightCacheDaemon = original


def _native_interfaces():
    from importlib.metadata import version
    from inspect import signature

    from vllm.entrypoints.cli.preload import PreloadSubcommand
    from vllm.model_executor.model_loader.weight_cache import daemon

    expected_version = "0.33.0+dtk2610.torch2130.2611101131.g7364da"
    expected_parameters = (
        "global_rank", "local_rank", "vllm_config", "distributed_init_method",
        "socket_dir", "ready_queue", "is_draft", "dp_rank", "pp_rank", "seed_config",
    )
    native = daemon._run_daemon
    if version("vllm") != expected_version or tuple(signature(native).parameters) != expected_parameters:
        raise RuntimeError("Unverified vLLM preload daemon ABI")
    return PreloadSubcommand, daemon


def _preload_command(native_cmd, daemon):
    @wraps(native_cmd)
    def preload(args):
        from .quantization.glm53_preload import PRELOAD_FORMATS

        load_format = _resolve_load_format(args)
        if load_format not in PRELOAD_FORMATS:
            return native_cmd(args)

        args = copy(args)
        args.load_format = load_format
        worker = _run_with_plugins
        if args.prefill_context_parallel_size != 1:
            if (
                args.prefill_context_parallel_size != 8
                or args.tensor_parallel_size != 1 or args.pipeline_parallel_size != 1
                or args.decode_context_parallel_size != 1
                or args.data_parallel_size != 1
                or args.data_parallel_size_local not in (None, 1)
                or args.data_parallel_rank is not None
                or args.data_parallel_start_rank is not None
                or args.nnodes != 1 or args.node_rank != 0
                or not args.enable_expert_parallel or args.enable_eplb
            ):
                raise ValueError("GLM-5.3 PCP preload requires single-node TP1/PCP8/EP8")
            # Stock vLLM preload plans ranks over TP/PP/DP only. Use DP8 to
            # load the same EP shards, then publish the matching PCP cache key.
            args.prefill_context_parallel_size = 1
            args.data_parallel_size = 8
            args.data_parallel_size_local = 8
            worker = _run_pcp8_with_plugins
        elif os.environ.get("GLM53_PRELOAD_PCP8") == "1":
            worker = _run_pcp8_with_plugins

        _load_preload_plugins(load_format)
        native_worker = daemon._run_daemon
        daemon._run_daemon = worker
        try:
            return native_cmd(args)
        finally:
            daemon._run_daemon = native_worker

    return preload


def install_native_preload_cli():
    global _native_cli
    if _native_cli is not None:
        if not native_preload_cli_is_healthy():
            raise RuntimeError("GLM-5.3 preload command binding changed")
        return
    subcommand, daemon = _native_interfaces()
    preload = _preload_command(subcommand.cmd, daemon)
    # vLLM initializes general plugins while constructing its CLI parsers,
    # before it captures this subcommand's callback for dispatch.
    subcommand.cmd = staticmethod(preload)
    _native_cli = os.getpid(), subcommand, preload


def native_preload_cli_is_healthy():
    if _native_cli is None:
        return False
    pid, subcommand, preload = _native_cli
    return pid == os.getpid() and subcommand.cmd is preload


def run_cli():
    """Compatibility entry point for callers using the previous command."""
    from vllm.entrypoints.cli.main import main

    subcommand, daemon = _native_interfaces()
    native_cmd = subcommand.cmd
    subcommand.cmd = staticmethod(_preload_command(native_cmd, daemon))
    try:
        main()
    finally:
        subcommand.cmd = staticmethod(native_cmd)


if __name__ == "__main__":
    run_cli()
