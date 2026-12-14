# SPDX-License-Identifier: Apache-2.0
"""Install packaged model fusions at the qualified call sites."""

import ast
import __future__
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
from textwrap import dedent

import torch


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
    def __init__(self):
        folder = os.environ.get("VLLM_HCU_GFX936_FUSION_AUDIT")
        self.folder = Path(folder) if folder else None
        self.after = os.environ.get("VLLM_HCU_GFX936_AUDIT_AFTER")
        self.source_sha256 = {}
        self.log = None

    def installed(self):
        if self.folder is not None:
            self.folder.mkdir(parents=True, exist_ok=True)
            marker = self.folder / f"roi-installed-{os.getpid()}.json"
            marker.write_text(json.dumps({"source_sha256": self.source_sha256}) + "\n")

    def observe(self, kind, rows, variant):
        if self.folder is None:
            return
        if self.after:
            if not os.path.exists(self.after):
                return
            self.after = None
        if self.log is None:
            self.log = (self.folder / f"roi-routes-{os.getpid()}.tsv").open("a", buffering=1)
        self.log.write(f"{kind}\t{rows}\t{variant}\n")


class Policy:
    def __init__(self, name, audit):
        self.data = json.loads((_POLICY / f"{name}.json").read_text())
        self.audit = audit

    def verify(self, modules):
        digests = {}
        for module in modules:
            with open(module.__file__, "rb") as source:
                digests[module.__name__] = hashlib.file_digest(source, "sha256").hexdigest()
        if digests != self.data["source_sha256"]:
            raise RuntimeError("The installed fusion interfaces differ from the qualified runtime")
        self.audit.source_sha256.update(digests)

    def config(self, kind, rows, variant=""):
        table = self.data["configs"].get(kind, {}).get(variant, {})
        return table.get(str(rows), table.get(f"band:{(rows - 1).bit_length()}"))

    def observe(self, kind, rows, variant=""):
        self.audit.observe(kind, rows, variant)


def _source(fn):
    lines, lineno = inspect.getsourcelines(fn)
    tree = ast.parse(dedent("".join(lines)))
    tree.body[0].decorator_list.clear()
    return tree, lineno


def _compile(fn, tree, lineno, bindings):
    fn.__globals__.update(bindings)
    ast.increment_lineno(ast.fix_missing_locations(tree), lineno - 1)
    scope = {}
    future = fn.__code__.co_flags & __future__.annotations.compiler_flag
    exec(compile(tree, fn.__code__.co_filename, "exec", flags=future, dont_inherit=True),
         fn.__globals__, scope)
    return functools.update_wrapper(scope[tree.body[0].name], fn)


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
        if not attached:
            for install_fusion in installers:
                install_fusion(module, model, audit)
            audit.installed()
            attached = True

    cls.__init__ = init
