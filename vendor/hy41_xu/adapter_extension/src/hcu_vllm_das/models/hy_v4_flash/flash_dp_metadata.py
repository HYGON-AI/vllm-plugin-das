# SPDX-License-Identifier: Apache-2.0
"""Optional single-node MRV2 metadata transport inside the native1536 hook."""
from types import MethodType
import weakref


def supported(config):
    # Called only after the full native LL runtime validation.
    p = config.parallel_config
    return (config.use_v2_model_runner
            and config.model_config.hf_text_config.model_type == 'hy_v4_flash'
            and config.model_config.hf_text_config.flash_deepep_native1536
            and p.enable_expert_parallel and p.data_parallel_backend == 'mp'
            and not p.enable_elastic_ep and not p.enable_dbo and p.nnodes == 1
            and p.data_parallel_size == p.data_parallel_size_local == 8
            and all(getattr(p, name) == 1 for name in (
                'tensor_parallel_size', 'pipeline_parallel_size',
                'prefill_context_parallel_size', 'decode_context_parallel_size')))


def compose(runner, native_execute, config):
    """Do not install a second execute_model hook over DFly's active-row mask."""
    from ...environment import custom_ops_enabled
    import os

    if (os.environ.get('HY41_D8_LOCAL_SUM')!='1' or not custom_ops_enabled()
            or not supported(config) or config.cache_config.cache_dtype!='fp8_ds_mla'
            or getattr(config.speculative_config,'method',None)!='dfly'
            or getattr(config.speculative_config,'num_speculative_tokens',None)!=5):
        return native_execute

    from vllm.v1.worker.gpu import dp_utils
    from vllm.logger import init_logger
    from ...adapter_api import adapter_module
    from ...hy4_dp_metadata import _GroupProxy, _bind_native

    result, transport = bind_transport(runner, native_execute, dp_utils,
                                       adapter_module('cpu_metadata'), _GroupProxy, _bind_native)
    init_logger(__name__).info('HY4 Flash DP metadata shared SUM rank=%d enabled=%s',
                               runner.dp_rank, transport is not None)
    if transport is not None:
        weakref.finalize(runner, transport.close)
        print("DP8_LOCAL_SUM_READY",runner.dp_rank,flush=True)
    return result


def bind_transport(runner, native_execute, utils, backend, proxy_type, bind):
    """Only redirect the one 7 x 8 CPU int32 SUM. Never synthesize votes."""
    group = utils.get_dp_group()
    if (group.world_size != 8 or runner.dp_size != group.world_size
            or runner.dp_rank != group.rank_in_group or native_execute.__self__ is not runner):
        raise RuntimeError('Flash DP runner and process group disagree')
    proxy = proxy_type(group, utils.get_dp_group)
    sync = bind(utils.sync_cudagraph_and_dp_padding, {'get_dp_group': lambda: proxy})
    dispatch = bind(utils.dispatch_cg_and_sync_dp, {'sync_cudagraph_and_dp_padding': sync})
    execute = bind(native_execute.__func__, {'dispatch_cg_and_sync_dp': dispatch})
    # All workers call the existing adapter bootstrap in the same order.
    # Bootstrap collectively agrees fallback. A failure after setup is fatal.
    proxy.transport = backend.create_transport(group, 7 * group.world_size)
    if proxy.transport is None:
        return native_execute, None
    return MethodType(execute, runner), proxy.transport
