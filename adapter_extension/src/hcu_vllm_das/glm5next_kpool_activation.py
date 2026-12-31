# SPDX-License-Identifier: Apache-2.0
"""Register the GLM5Next pooled indexer via vLLM's public CustomOp hook."""
from hashlib import sha256
from pathlib import Path

from hcu_adapter.extensions import ExtensionCommitError, ExtensionSpec

from .adapter_api import adapter_module
from .environment import optional_custom_ops_allowed

ENTRY = "das_hcu_glm5next_kpool"
FACTOR = "VLLM_HCU_GLM5NEXT_KPOOL_POLICY"
_lifecycle = adapter_module("runtime_lifecycle").ProcessLocalLifecycle(runtime_action=ENTRY)
_state = None


def check_health():
    _lifecycle.require_runtime_healthy()
    if _state is None:
        return
    registry, factors, original, replacement, _ = _state
    if (registry.get(original.__name__) is not replacement
            or replacement.name != original.name
            or factors.get(FACTOR) is not compile_factor):
        raise ExtensionCommitError("GLM5Next Kpool registration changed owner")


def compile_factor():
    check_health()
    return _state[-1]


def activate(context):
    def publish():
        global _state
        from vllm.platforms import current_platform
        if (current_platform.device_name != "hcu" or not current_platform.is_rocm()
                or not optional_custom_ops_allowed()):
            return
        from .extension import _require_vllm_release_line
        _require_vllm_release_line(context.vllm_version)
        from vllm import envs
        from vllm.config import vllm as core
        from vllm.model_executor.custom_op import op_registry_oot
        from . import glm5next_kpool as impl
        from .graph_defaults import register_breakable_architectures
        original = impl.native.SparseAttnIndexerKpool
        replacement = impl.HcuGlm5NextKpool
        factors = envs.environment_variables
        if original.__name__ in op_registry_oot or FACTOR in factors:
            raise RuntimeError("GLM5Next Kpool found an existing registry owner")
        from vllm.v1.attention.ops import rocm_aiter_mla_sparse

        digest = sha256()
        for file in (__file__, impl.__file__, impl.native.__file__, rocm_aiter_mla_sparse.__file__):
            digest.update(Path(file).read_bytes())
        for module in ("glm_pd_kpool.py", "glm_pd_profile.py", "glm_state.py", "glm_pcp.py"):
            digest.update(Path(__file__).with_name(module).read_bytes())
        try:
            original.register_oot()(replacement)
            replacement.name = original.name
            from hcu_adapter.bridges.vllm_model_load import register_post_model_load
            register_post_model_load("glm5next-pd", _pd_loaded, applies_to=_pd_applies)
            register_breakable_architectures(
                core, core.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES,
                when=impl.use_packed_breakable,
            )
            factors[FACTOR] = compile_factor
            _state = op_registry_oot, factors, original, replacement, digest.hexdigest()
            check_health()
        except BaseException as error:
            raise ExtensionCommitError("GLM5Next Kpool publication failed") from error

    _lifecycle.run_once(ENTRY, publish)
    check_health()


def extension_spec():
    return ExtensionSpec(
        name=ENTRY, api_version=1, priority=54,
        capabilities=frozenset({"glm5next-kpool"}),
        activate=activate, check_health=check_health,
    )


def _pd_loaded(context):
    from .glm_pd_profile import pd_role

    role = pd_role(context.vllm_config)
    if not role:
        return
    from .glm5next_kpool import HcuGlm5NextKpool, native

    runner = context.worker.model_runner
    target = runner.get_model()
    draft = runner.get_draft_model()
    spec = getattr(context.vllm_config, "speculative_config", None)
    if draft is None and getattr(spec, "method", None) == "mtp":
        raise RuntimeError("GLM P/D MTP draft model missing")

    # Shared target layers cannot establish coverage for the MTP indexer.
    seen = set()
    for name, model in (("target", target), ("draft", draft)):
        if name == "draft" and model is None:
            continue
        layers = [m for m in model.modules()
                  if isinstance(m, native.SparseAttnIndexerKpool) and id(m) not in seen]
        if not layers or any(not isinstance(m, HcuGlm5NextKpool)
                             or not callable(getattr(m, "_pd_forward", None)) for m in layers):
            raise RuntimeError(f"GLM P/D KPool binding incomplete for {name}")
        seen.update(map(id, layers))
    if role == "kv_producer":
        from .glm_state import install
        install(runner)


def _pd_applies(context):
    from .glm_pd_profile import pd_role

    return not context.load_dummy_weights and pd_role(context.vllm_config) is not None
