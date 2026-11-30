# SPDX-License-Identifier: Apache-2.0
"""Run the pinned vLLM preload CLI with general plugins in each spawned rank."""

import os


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
    args = (global_rank, local_rank, vllm_config, *args)
    if os.environ.get("GLM53_PRELOAD_PCP8") != "1":
        return daemon._run_daemon(*args, **kwargs)

    from dataclasses import replace

    from vllm.distributed import get_dp_group, get_ep_group, get_pcp_group
    from vllm.logger import init_logger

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
        return daemon._run_daemon(*args, **kwargs)
    finally:
        daemon.WeightCacheDaemon = original


def run_cli():
    from importlib.metadata import version
    from inspect import signature

    from vllm.entrypoints.cli.main import main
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
    native_cmd = PreloadSubcommand.cmd

    def preload(args):
        # Native preload serializes this load format into both target and
        # draft rank configs, so workers inherit the parent's decision.
        args.load_format = _resolve_load_format(args)
        _load_preload_plugins(args.load_format)
        return native_cmd(args)

    # The official command resolves this callable when spawning ranks.
    # Keep the import and plugin initialization in the child target so the
    # fresh interpreter can first finish unpickling the process and config.
    PreloadSubcommand.cmd = staticmethod(preload)
    daemon._run_daemon = _run_with_plugins
    try:
        main()
    finally:
        daemon._run_daemon = native
        PreloadSubcommand.cmd = staticmethod(native_cmd)


if __name__ == "__main__":
    run_cli()
