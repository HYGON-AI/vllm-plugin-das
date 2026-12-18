# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Node-local pinned host weights exported by weight-cache daemons."""

import fcntl
import math
import mmap
import os
import socket
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np
import torch

from vllm.platforms import current_platform

_exporting_host_weights = ContextVar("exporting_host_weights", default=False)
_SEALS = fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL


@contextmanager
def export_host_weights():
    token = _exporting_host_weights.set(True)
    try:
        yield
    finally:
        _exporting_host_weights.reset(token)


def is_exporting_host_weights() -> bool:
    return _exporting_host_weights.get()


def _release(mapping: mmap.mmap, pointer: int, owner_fd: int | None) -> None:
    try:
        current_platform.cudart().cudaHostUnregister(pointer)
    finally:
        if owner_fd is not None:
            os.close(owner_fd)
    # The mapping must survive until registration is removed.
    del mapping


def _map_tensor(
    fd: int, shape: tuple[int, ...], dtype: torch.dtype, *, exporting: bool
) -> torch.Tensor:
    size = math.prod(shape) * dtype.itemsize
    if size <= 0 or os.fstat(fd).st_size != size:
        raise ValueError("Host weight storage does not match its tensor shape")
    if fcntl.fcntl(fd, fcntl.F_GET_SEALS) & _SEALS != _SEALS:
        raise ValueError("Host weight storage lacks immutable size seals")
    mapping = mmap.mmap(fd, size, flags=mmap.MAP_SHARED)
    array = np.frombuffer(mapping, dtype=np.uint8)
    tensor = torch.from_numpy(array).view(dtype).view(shape)
    pointer = tensor.data_ptr()
    result = current_platform.cudart().cudaHostRegister(pointer, size, 0)
    if int(getattr(result, "value", result)) != 0:
        raise RuntimeError(f"Pinning shared host weights failed: {result}")
    if not tensor.is_pinned():
        current_platform.cudart().cudaHostUnregister(pointer)
        raise RuntimeError("Shared host weights require pinned storage")
    finalizer = weakref.finalize(array, _release, mapping, pointer, fd if exporting else None)
    finalizer.atexit = False
    if exporting:
        tensor.untyped_storage()._vllm_host_weight_fd = fd
    return tensor


def allocate_host_weight(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    fd = os.memfd_create("vllm-host-weight", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        os.ftruncate(fd, math.prod(shape) * dtype.itemsize)
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, _SEALS)
        return _map_tensor(fd, shape, dtype, exporting=True)
    except BaseException:
        os.close(fd)
        raise


@dataclass
class HostWeightHandle:
    shape: tuple[int, ...]
    dtype: torch.dtype
    _fd: int | None = None
    _received: bool = False

    def __getstate__(self):
        return self.shape, self.dtype

    def __setstate__(self, state):
        self.shape, self.dtype = state
        self._fd = None
        self._received = False

    def send(self, connection: socket.socket) -> None:
        if self._fd is None or self._received:
            raise ValueError("Host weights are not owned by this daemon")
        socket.send_fds(connection, [b"H"], [self._fd])

    def receive(self, connection: socket.socket) -> None:
        if self._received:
            raise ValueError("Duplicate host weight descriptor")
        marker, descriptors, flags, _ = socket.recv_fds(connection, 1, 1)
        if marker != b"H" or len(descriptors) != 1 or flags & socket.MSG_CTRUNC:
            for fd in descriptors:
                os.close(fd)
            raise ConnectionError("Incomplete host weight descriptor")
        self._fd = descriptors[0]
        self._received = True
        os.set_inheritable(self._fd, False)

    def close(self) -> None:
        if self._received and self._fd is not None:
            fd, self._fd = self._fd, None
            os.close(fd)

    def __del__(self) -> None:
        self.close()

    def rebuild(self) -> torch.Tensor:
        if not self._received or self._fd is None:
            raise ValueError("Missing received host weight descriptor")
        try:
            return _map_tensor(self._fd, self.shape, self.dtype, exporting=False)
        finally:
            self.close()


def get_host_weight_handle(tensor: torch.Tensor) -> HostWeightHandle | None:
    if tensor.layout != torch.strided:
        return None
    storage = tensor.untyped_storage()
    fd = getattr(storage, "_vllm_host_weight_fd", None)
    if fd is None:
        return None
    if (
        not tensor.is_pinned() or not tensor.is_contiguous()
        or tensor.storage_offset() or tensor.nbytes != storage.nbytes()
    ):
        raise ValueError("Host weight IPC requires the complete pinned allocation")
    return HostWeightHandle(tuple(tensor.shape), tensor.dtype, _fd=fd)
