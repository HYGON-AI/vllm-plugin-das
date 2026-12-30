# SPDX-License-Identifier: Apache-2.0
"""Install packaged model fusions at the qualified call sites."""

import ast
import __future__
from contextlib import suppress
import functools
import inspect
import json
import logging
import os
from pathlib import Path
from textwrap import dedent

import torch

from vllm_hcu.platforms import envs as henvs

from ._hash import sha256_file


_POLICY = Path(__file__).resolve().with_name("policy")


@functools.lru_cache(maxsize=4)
def _gfx936(device):
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx936"


def eager(tensor):
    return (tensor.is_cuda and tensor.dtype == torch.bfloat16
            and not torch.is_grad_enabled() and _gfx936(tensor.device)
            and not torch.cuda.is_current_stream_capturing())


class _Audit:
    """Optional diagnostics must never change installation or inference."""

    def __init__(self, variable="VLLM_HCU_GFX936_FUSION_AUDIT", prefix="roi-routes"):
        folder = os.environ.get(variable)
        self.folder = Path(folder) if folder else None
        self.prefix = prefix
        self.after = os.environ.get("VLLM_HCU_GFX936_AUDIT_AFTER")
        self.source_sha256 = {}
        self.log = None

    def _disable(self, error):
        self.folder = None
        if self.log is not None:
            with suppress(OSError):
                self.log.close()
            self.log = None
        logging.getLogger(__name__).warning(
            "Disabling gfx936 audit (%s): %s", self.prefix, error
        )

    def installed(self):
        if self.folder is None:
            return
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            marker = self.folder / f"roi-installed-{os.getpid()}.json"
            marker.write_text(json.dumps({"source_sha256": self.source_sha256}) + "\n")
        except OSError as error:
            self._disable(error)

    def observe(self, kind, rows, variant):
        if self.folder is None:
            return
        try:
            if self.after:
                if not os.path.exists(self.after):
                    return
                self.after = None
            if self.log is None:
                self.folder.mkdir(parents=True, exist_ok=True)
                path = self.folder / f"{self.prefix}-{os.getpid()}.tsv"
                self.log = path.open("a", buffering=1)
            self.log.write(f"{kind}\t{rows}\t{variant}\n")
        except OSError as error:
            self._disable(error)


class Policy:
    def __init__(self, name, audit):
        self.data = json.loads((_POLICY / f"{name}.json").read_text())
        self.audit = audit

    def verify(self, modules):
        digests = {module.__name__: sha256_file(module.__file__) for module in modules}
        if digests != self.data["source_sha256"]:
            raise RuntimeError("The installed fusion interfaces differ from the qualified runtime")
        self.audit.source_sha256.update(digests)

    def config(self, kind, rows, variant=""):
        table = self.data["configs"].get(kind, {}).get(variant, {})
        return table.get(str(rows), table.get(f"band:{(rows - 1).bit_length()}"))

    def observe(self, kind, rows, variant=""):
        self.audit.observe(kind, rows, variant)


def _can_rewrite(fn, name, module_name):
    # File hashes cannot identify runtime decorators. Recompiling a wrapper
    # would either drop its behavior or use the wrong globals/closure.
    return (inspect.isfunction(fn) and not hasattr(fn, "__wrapped__")
            and not fn.__closure__ and fn.__code__.co_name == name
            and fn.__globals__.get("__name__") == module_name)


def _source(fn):
    # Read the exact code object, never inspect's implicitly unwrapped target.
    lines, lineno = inspect.getsourcelines(fn.__code__)
    tree = ast.parse(dedent("".join(lines)))
    tree.body[0].decorator_list.clear()
    return tree, lineno


def _compile(fn, tree, lineno, bindings):
    ast.increment_lineno(ast.fix_missing_locations(tree), lineno - 1)
    scope = {}
    future = fn.__code__.co_flags & __future__.annotations.compiler_flag
    exec(compile(tree, fn.__code__.co_filename, "exec", flags=future, dont_inherit=True),
         fn.__globals__, scope)
    replacement = functools.update_wrapper(scope[tree.body[0].name], fn)
    fn.__globals__.update(bindings)
    return replacement


def _name(value, name):
    return isinstance(value, ast.Name) and value.id == name


def install(module, installers):
    audit = _Audit()
    cls = module.Qwen3_5MoeForConditionalGeneration
    native = cls.__init__
    attached = False

    @functools.wraps(native)
    def init(model, *args, **kwargs):
        nonlocal attached
        native(model, *args, **kwargs)
        if not attached and henvs.optional_custom_op_enabled():
            for install_fusion in installers:
                install_fusion(module, model, audit)
            attached = True
            audit.installed()

    cls.__init__ = init
