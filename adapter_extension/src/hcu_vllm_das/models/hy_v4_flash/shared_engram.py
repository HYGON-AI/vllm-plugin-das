# SPDX-License-Identifier: Apache-2.0
"""Local, source-owned shared storage for frozen BF16 Flash Engram tables."""

from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass
import fcntl
import gc
import hashlib
import json
import logging
import mmap
import os
from pathlib import Path
import re
import signal
import socket
import stat
import struct
import time
import weakref

logger = logging.getLogger(__name__)
_TABLE = re.compile(
    r"model\.layers\.(\d+)\.(engram|engram_layer)\."
    r"multi_head_embedding\.embedding\.weight"
)
_failed_registrations = []


def checkpoint_tables(model):
    model = Path(model)
    config_bytes = (model / "config.json").read_bytes()
    index_bytes = (model / "model.safetensors.index.json").read_bytes()
    config = json.loads(config_bytes)
    config = config.get("text_config", config)
    if config.get("model_type") != "hy_v4_flash":
        raise ValueError("Shared Engram requires a HY4 Flash checkpoint")
    tables = {}
    for name, filename in json.loads(index_bytes)["weight_map"].items():
        match = _TABLE.fullmatch(name)
        if match is None:
            continue
        layer, kind = match.groups()
        layer_id = int(layer) + (kind == "engram_layer")
        path = model / filename
        if path.parent.resolve() != model.resolve() or not path.is_file():
            raise ValueError("Shared Engram requires local checkpoint shard files")
        if layer_id in tables:
            raise ValueError("Duplicate shared Engram checkpoint table")
        info = path.stat()
        tables[layer_id] = {"name": name, "filename": filename,
                            "file_bytes": info.st_size, "mtime_ns": info.st_mtime_ns}
    if not tables or set(tables) != set(config.get("engram_layer_ids") or ()):
        raise ValueError("Shared Engram checkpoint layer declarations do not match")
    digest = hashlib.sha256(config_bytes + b"\0" + index_bytes)
    digest.update(json.dumps(tables, sort_keys=True).encode())
    return digest.hexdigest(), tables


@dataclass(frozen=True)
class SharedEngramSpec:
    socket_path: str
    run_id: str
    checkpoint_id: str

    def __post_init__(self):
        path = Path(self.socket_path)
        if not path.is_absolute() or len(os.fsencode(path)) > 100:
            raise ValueError("Shared Engram needs a short absolute local socket path")
        if re.fullmatch(r"[0-9a-f]{32}", self.run_id) is None:
            raise ValueError("Shared Engram requires a fresh 128-bit hexadecimal run_id")
        if re.fullmatch(r"[0-9a-f]{64}", self.checkpoint_id) is None:
            raise ValueError("Invalid shared Engram checkpoint identity")


def configured_spec(vllm_config, cpu_offload):
    option = (getattr(vllm_config, "additional_config", None) or {}).get(
        "hyv4_flash_engram_shared"
    )
    if option is None:
        return None
    if not isinstance(option, dict) or set(option) != {"socket", "run_id"}:
        raise ValueError("hyv4_flash_engram_shared requires only socket and run_id")
    if not cpu_offload or vllm_config.parallel_config.tensor_parallel_size != 1:
        raise ValueError("Shared Flash Engram currently requires CPU offload and TP1")
    if vllm_config.load_config.load_format not in ("auto", "safetensors"):
        raise ValueError("Shared Flash Engram requires real local safetensors weights")
    identity, _ = checkpoint_tables(vllm_config.model_config.model)
    return SharedEngramSpec(option["socket"], option["run_id"], identity)


def _private_directory(path):
    info = path.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError("Shared Engram socket directory must be private to its owner")


def _same_user(connection):
    _, uid, _ = struct.unpack("3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    if uid != os.geteuid():
        raise ValueError("Shared Engram peer has a different owner")


class SharedEngramOwner:
    """Load once and pass memfd references; client mappings outlive the owner."""

    def __init__(self, spec):
        self.spec = spec
        self.tables = {}
        self.listener = None
        self.socket_inode = None
        self.lock_inode = None
        self.lock_path = Path(spec.socket_path + ".register")
        _private_directory(Path(spec.socket_path).parent)

    def add_table(self, layer_id, value):
        import torch

        if self.listener is not None or layer_id in self.tables:
            raise ValueError("Shared Engram tables are immutable after publication")
        if value.device.type != "cpu" or value.dtype != torch.bfloat16 or value.ndim != 2:
            raise ValueError("Shared Engram owner accepts CPU BF16 tables only")
        nbytes = value.numel() * value.element_size()
        if not nbytes or value.shape[1] != 96:
            raise ValueError("Shared Flash Engram requires nonempty width-96 tables")
        rounded = (nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
        fd = os.memfd_create(f"hy4-engram-shared-{layer_id}", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        mapping = None
        tensor = None
        try:
            os.ftruncate(fd, rounded)
            fcntl.fcntl(fd, fcntl.F_ADD_SEALS,
                        fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL)
            mapping = mmap.mmap(fd, rounded, flags=mmap.MAP_SHARED)
            mapping.madvise(mmap.MADV_NOHUGEPAGE)
            tensor = torch.frombuffer(mapping, dtype=value.dtype, count=value.numel()).view(value.shape)
            tensor.copy_(value)
            self.tables[layer_id] = (fd, mapping, tensor)
        except BaseException:
            del tensor
            gc.collect()
            if mapping is not None:
                mapping.close()
            os.close(fd)
            raise

    def listen(self):
        if self.listener is not None or not self.tables:
            raise ValueError("Shared Engram owner is already published or empty")
        lock = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        self.lock_inode = os.fstat(lock).st_ino
        os.close(lock)
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.listener.bind(self.spec.socket_path)
        os.chmod(self.spec.socket_path, 0o600)
        self.socket_inode = Path(self.spec.socket_path).stat().st_ino
        self.listener.listen(32)
        self.listener.settimeout(0.5)

    def serve_once(self):
        try:
            connection, _ = self.listener.accept()
        except socket.timeout:
            return
        with connection:
            connection.settimeout(10)
            try:
                _same_user(connection)
                request = json.loads(connection.recv(4096))
                if (request.get("run_id") != self.spec.run_id
                        or request.get("checkpoint_id") != self.spec.checkpoint_id):
                    raise ValueError("Shared Engram run/checkpoint identity mismatch")
                fd, _, tensor = self.tables[request["layer_id"]]
                reply = {"run_id": self.spec.run_id, "checkpoint_id": self.spec.checkpoint_id,
                         "layer_id": request["layer_id"], "shape": list(tensor.shape),
                         "dtype": "bfloat16", "file_bytes": os.fstat(fd).st_size,
                         "inode": os.fstat(fd).st_ino}
                connection.sendmsg([json.dumps(reply).encode()],
                                   [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array("i", [fd]))])
            except (ValueError, KeyError, TypeError, OSError) as error:
                try:
                    connection.send(json.dumps({"error": str(error)}).encode())
                except OSError:
                    logger.exception("Shared Engram peer disconnected")

    def close(self):
        if self.listener is not None:
            self.listener.close()
            self.listener = None
        for path, inode in ((Path(self.spec.socket_path), self.socket_inode),
                            (self.lock_path, self.lock_inode)):
            if inode is not None and path.exists() and path.stat().st_ino == inode:
                path.unlink()
        while self.tables:
            _, (fd, mapping, tensor) = self.tables.popitem()
            del tensor
            gc.collect()
            mapping.close()
            os.close(fd)


def receive_table(spec, layer_id, shape):
    """Map the owner's FD without copying or initializing another table."""
    import numpy as np
    import torch

    _private_directory(Path(spec.socket_path).parent)
    descriptors = array("i")
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as connection:
        connection.settimeout(30)
        connection.connect(spec.socket_path)
        _same_user(connection)
        connection.send(json.dumps({"run_id": spec.run_id, "checkpoint_id": spec.checkpoint_id,
                                    "layer_id": layer_id}).encode())
        data, ancillary, flags, _ = connection.recvmsg(
            4096, socket.CMSG_SPACE(4 * descriptors.itemsize), socket.MSG_CMSG_CLOEXEC
        )
    for level, kind, contents in ancillary:
        if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
            descriptors.frombytes(contents[:len(contents) // descriptors.itemsize * descriptors.itemsize])
    mapping = None
    try:
        reply = json.loads(data)
        expected = {"run_id": spec.run_id, "checkpoint_id": spec.checkpoint_id,
                    "layer_id": layer_id, "shape": list(shape), "dtype": "bfloat16"}
        if (flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(descriptors) != 1
                or any(reply.get(k) != v for k, v in expected.items())):
            raise ValueError(f"Shared Engram descriptor mismatch: {reply}")
        info = os.fstat(descriptors[0])
        nbytes = shape[0] * shape[1] * 2
        rounded = (nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
        if info.st_size != rounded or reply["file_bytes"] != rounded or reply["inode"] != info.st_ino:
            raise ValueError("Shared Engram backing storage size or inode mismatch")
        mapping = mmap.mmap(descriptors[0], rounded, flags=mmap.MAP_SHARED)
        owner = np.frombuffer(mapping, dtype=np.uint8, count=nbytes)
        tensor = torch.from_numpy(owner).view(torch.bfloat16).view(shape)
        return tensor, mapping, owner, reply
    except BaseException:
        if mapping is not None:
            mapping.close()
        raise
    finally:
        for fd in descriptors:
            os.close(fd)


def _release(mapping, pointers, hip):
    failed = False
    for pointer in reversed(pointers):
        try:
            hip.unregister(pointer)
        except Exception:
            failed = True
            logger.exception("Shared Flash Engram host unregister failed")
    if failed:
        _failed_registrations.append((mapping, pointers, hip))


def attach_registered(spec, layer_id, value):
    import torch
    from hcu_vllm_das.engram_host import runtime

    if value.device.type != "cpu" or value.dtype != torch.bfloat16 or value.ndim != 2:
        raise ValueError("Shared Flash Engram supports CPU BF16 checkpoint tables only")
    from .engram_timing import record_attach

    started = time.monotonic_ns()
    tensor, mapping, owner, reply = receive_table(spec, layer_id, value.shape)
    received = time.monotonic_ns()
    pointers = []
    hip = runtime()
    try:
        rows = value.shape[0]
        samples = sorted({0, rows - 1, *(i * 104729 % rows for i in range(64))})
        if not torch.equal(tensor[samples], value[samples]):
            raise ValueError("Shared Engram samples differ from the model's checkpoint")
        checked = time.monotonic_ns()
        # Serialize HIP registration across independent model worker processes.
        with Path(spec.socket_path + ".register").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            locked = time.monotonic_ns()
            pointer = tensor.data_ptr()
            # HIP may map separate host registrations to unrelated GPU VAs.
            # The UVA Tensor is one contiguous table, so it must have one
            # registration covering its entire extent.
            hip.register(pointer, len(mapping))
            registered = time.monotonic_ns()
            pointers.append(pointer)
            if not tensor.is_pinned() or not hip.device_pointer(pointer):
                raise RuntimeError("Shared Engram registration did not produce pinned UVA storage")
            validated = time.monotonic_ns()
        ended = time.monotonic_ns()
    except BaseException:
        _release(mapping, pointers, hip)
        raise
    finalizer = weakref.finalize(owner, _release, mapping, pointers, hip)
    finalizer.atexit = False
    record_attach(
        layer_id=layer_id, inode=reply["inode"], mapped_bytes=len(mapping),
        run_id=spec.run_id, mode="shared", started_ns=started, received_ns=received,
        checked_ns=checked, locked_ns=locked, registered_ns=registered,
        validated_ns=validated, ended_ns=ended,
    )
    logger.info("Shared Flash Engram layer %d: inode=%d, bytes=%d",
                layer_id, reply["inode"], len(mapping))
    return tensor


def main(args):
    from safetensors import safe_open
    import torch

    torch.set_num_threads(8)
    identity, tables = checkpoint_tables(args.model)
    spec = SharedEngramSpec(str(args.socket), args.run_id, identity)
    owner = SharedEngramOwner(spec)
    try:
        for layer_id, row in sorted(tables.items()):
            with safe_open(str(args.model / row["filename"]), framework="pt", device="cpu") as weights:
                value = weights.get_tensor(row["name"])
                owner.add_table(layer_id, value)
                del value
            print(json.dumps({"phase": "loaded", "layer_id": layer_id}), flush=True)
        owner.listen()
        print(json.dumps({"phase": "ready", "checkpoint_id": identity,
                          "socket": str(args.socket), "run_id": args.run_id}), flush=True)
        while True:
            owner.serve_once()
    finally:
        owner.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        main(parser.parse_args())
    except KeyboardInterrupt:
        pass
