"""A slow checkpoint reader must not be overtaken by native IPC startup."""

from datetime import timedelta
from pathlib import Path
import time
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _rank(rank, directory):
    from hcu_vllm_das.models.hy_v4_flash import megamoe_w4a8 as flash

    root = Path(directory)
    dist.init_process_group('gloo', init_method='file://' + str(root / 'store'),
                            rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        if rank == 1:
            time.sleep(0.75)
        (root / f'loaded_{rank}').touch()
        barriers = []

        def barrier():
            barriers.append(True)
            dist.barrier(group=dist.group.WORLD)

        def native_pack(method, layer):
            assert all((root / f'loaded_{peer}').exists() for peer in range(2)), (
                'Native GPU collective started before all expert weights were loaded')

        ep = NS(barrier=barrier)
        layer = NS(w13_weight_packed=torch.empty(1))
        with patch.object(flash, 'get_ep_group', return_value=ep), \
                patch.object(flash, 'validate_moe'), \
                patch.object(flash.HcuDSV41W4A8MegaMoEMethod, '_process_weights', native_pack):
            for _ in range(2):
                method = object.__new__(flash.FlashMegaMoEMethod)
                method._config = None
                method.moe = NS(hidden_dim=8, in_dtype=torch.bfloat16)
                method._graph_output_capacity = 2
                method._process_weights(layer)
        assert len(barriers) == 1, 'Loading synchronization must occur only once per EP group'
    finally:
        dist.destroy_process_group()


def test_native_ipc_waits_for_the_slow_checkpoint_reader(tmp_path):
    mp.spawn(_rank, args=(str(tmp_path),), nprocs=2, join=True)
