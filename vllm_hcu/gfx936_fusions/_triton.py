# SPDX-License-Identifier: Apache-2.0
"""Triton binding loaded only when a provider declares a kernel."""

import base64
import hashlib

from triton.compiler.compiler import (
    CompiledKernel,
    get_cache_invalidating_env_vars,
    get_cache_key,
)
from triton.runtime.jit import JITFunction

from .aot import BinaryUnavailable, _binaries


class _BinaryKernel(JITFunction):
    def _do_compile(self, key, signature, device, constexprs, options, attrs, warmup):
        kernel_cache, _, _, backend, _ = self.device_caches[device]
        source = self.ASTSource(self, signature, constexprs, attrs)
        env = get_cache_invalidating_env_vars()
        options = backend.parse_options(options.__dict__)
        digest = hashlib.sha256(get_cache_key(source, backend, options, env).encode())
        cache_key = base64.b32encode(digest.digest()).decode().rstrip("=")
        folder = _binaries.get(cache_key)
        if folder is None:
            raise BinaryUnavailable(source.name)
        metadata = f"{source.name}.json"
        binary = f"{source.name}.hsaco"
        try:
            kernel = CompiledKernel(
                source,
                {metadata: str(folder / metadata), binary: str(folder / binary)},
                digest.hexdigest(),
            )
        except FileNotFoundError as error:
            # A cache cleaner may evict a file after bootstrap.
            if str(error.filename) not in (str(folder / metadata), str(folder / binary)):
                raise
            raise BinaryUnavailable(source.name) from error
        kernel_cache[key] = kernel
        return kernel
