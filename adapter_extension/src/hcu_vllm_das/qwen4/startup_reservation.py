# SPDX-License-Identifier: Apache-2.0
"""Optional allocator reservation while CPU-offloaded PLE tables initialize."""

import functools
import os
import torch

_reserved_devices = set()


def install_startup_reservation(model_class):
    original = model_class.__init__
    if getattr(original, "_hcu_qwen4_startup_reservation", False):
        return

    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        gib = float(os.getenv("HCU_QWEN4_STARTUP_RESERVE_GIB", '68'))
        if gib > 0 and torch.cuda.is_initialized():
            device = torch.cuda.current_device()
            arch = torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]
            config = kwargs.get("vllm_config")
            if (
                arch == "gfx938"
                and device not in _reserved_devices
                and config is not None
                and config.parallel_config.world_size == 1
            ):
                free, total = torch.cuda.mem_get_info(device)
                budget = config.cache_config.gpu_memory_utilization * total
                size = min(int(gib * 2**30), int(budget - 4 * 2**30))
                if size > 0 and free >= size + 2 * 2**30:
                    from vllm.logger import init_logger

                    log = init_logger("vllm.hcu_qwen4")
                    try:
                        reservation = torch.empty(
                            size, dtype=torch.uint8, device=device
                        )
                        del reservation
                        _reserved_devices.add(device)
                        log.info(
                            "Reserved %.2f GiB in the model allocator before CPU PLE initialization",
                            size / 2**30,
                        )
                    except torch.OutOfMemoryError:
                        log.info(
                            "Startup reservation lost the free-memory race; continuing normal allocation"
                        )
        original(self, *args, **kwargs)

    initialize._hcu_qwen4_startup_reservation = True
    model_class.__init__ = initialize
