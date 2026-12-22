# SPDX-License-Identifier: Apache-2.0
"""Share logical IndexPool selections across four replicated prefill workers."""


def shard_rows(x, rank):
    # Preserve each 128-row tile. Interleaving balances short causal prefixes.
    return x.reshape(16, 4, 128, *x.shape[1:])[:, rank].reshape(
        2048, *x.shape[1:]
    ).contiguous()


def restore_rows(gathered):
    return gathered.view(4, 16, 128, 511).transpose(0, 1).reshape(8192, 511)


def share_selection(ids, rank, gather):
    # A locally ineligible scorer uses its normal full result. It must still
    # participate in exactly the same collective as workers with a fast scorer.
    if ids.shape[0] == 8192:
        ids = shard_rows(ids, rank)
    return restore_rows(gather(ids.int().contiguous(), 0))


def use_shared_rows(enabled, tokens, width):
    # These dimensions come from the shared scheduler batch. Do not test
    # device layout, local backend availability or per-rank page IDs here.
    return enabled and tokens == 8192 and 2048 <= width <= 2304 and width % 64 == 0


def eligible(indexers, config):
    opt = config.additional_config
    # The existing iHC vote already certifies unpartitioned context, no
    # offload, no EP or DP, TP4 and the W4A8 8192-token scheduler contract.
    return (
        isinstance(opt, dict)
        and opt.get("hyv4_flash_share_indexpool") is True
        and opt.get("_hcu_hyv4_sp_prefill_v3") is True
        and len(indexers) == 12
        and all(
            i._deepgemm_scorer is not None
            and not i.use_mx_scales and i.num_heads == 16
            and i.ratio == 4 and i.group_budget == 511
            and i.logits_budget >= 8192 * 2304
            for i in indexers
        )
    )


def install(model, config):
    from pathlib import Path

    from .compressed_indexer import FlashCompressedIndexer
    from .tp_policy import agree_tp4_fast_path

    tp = config.parallel_config.tensor_parallel_size
    if tp != 4:
        return
    indexers = [m for m in model.modules() if isinstance(m, FlashCompressedIndexer)]
    enabled = agree_tp4_fast_path(tp, eligible(indexers, config), require_80_cu=True)
    if isinstance(config.additional_config, dict):
        config.additional_config = {
            **config.additional_config, "_hcu_hyv4_indexpool_tp_v1": enabled
        }
    c = config.compilation_config
    if c.cache_dir:
        c.cache_dir = str(Path(c.cache_dir) / f"indexpool-tp-v1-{int(enabled)}")
    for indexer in indexers:
        indexer._share_indexpool = enabled
