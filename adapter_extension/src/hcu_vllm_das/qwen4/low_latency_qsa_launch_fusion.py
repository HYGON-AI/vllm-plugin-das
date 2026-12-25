# SPDX-License-Identifier: Apache-2.0
"""Optional QSA launch reductions, with an explicit owner boundary for the gate."""
import ast
import hashlib
import inspect
import os
import textwrap
from functools import wraps

import torch

_audit = {"enabled": False, "mode": "0", "profiles": {}}


def audit():
    return {**_audit, "profiles": list(_audit["profiles"].values()),
            "counts_scope": "Python eager and graph capture calls, not graph replay"}


def _register_compile_boundary():
    from vllm.config import get_current_vllm_config_or_none
    config = get_current_vllm_config_or_none()
    if config is None:
        return  # Standalone numerical fixture, without a serving config.
    if config.model_config.enforce_eager:
        raise RuntimeError("QSA combo preserves the compiled FP32 gate; enforce_eager is unsupported")
    compilation = config.compilation_config
    if compilation.splitting_ops is None:
        raise RuntimeError("QSA combo requires initialized attention splitting ops")
    names = ["vllm::hcu_qwen4_qsa_gated_with_output",
             "vllm::hcu_qwen4_qsa_prepare_gated_with_output"]
    for name in names:
        if name not in compilation.splitting_ops:
            compilation.splitting_ops = [*compilation.splitting_ops, name]
    _audit["splitting_ops_registered"] = names


def make_owner_run(original, attention):
    """Retain indexer/cache transactions and replace only the attention call."""
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    fn = tree.body[0]
    fn.decorator_list = []
    count = 0
    for node in ast.walk(fn):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and ast.unparse(node.func) == "impl.forward"):
            node.func = ast.Name(id="_combined_attention", ctx=ast.Load())
            node.args.insert(0, ast.Name(id="impl", ctx=ast.Load()))
            node.keywords.append(ast.keyword(arg="gate", value=ast.Name(id="gate", ctx=ast.Load())))
            count += 1
    if count != 1:
        raise RuntimeError("QSA owner changed: expected one impl.forward transaction")
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__, _combined_attention=attention)
    exec(compile(tree, __file__, "exec"), namespace)
    rewritten = namespace[fn.name]
    rewritten._rewritten_source = ast.unparse(tree)
    return rewritten


def enable():
    mode = os.getenv("HCU_QWEN4_QSA_LAUNCH_FUSION", "0")
    if mode == "0":
        return
    if mode not in ("clear", "combo"):
        raise ValueError("HCU_QWEN4_QSA_LAUNCH_FUSION must be 0, clear, or combo")
    from vllm import envs
    if (envs.VLLM_BATCH_INVARIANT
            or torch.cuda.get_device_properties(0).gcnArchName.split(":", 1)[0] != "gfx938"):
        return
    if mode == "combo":
        # The draft model can own a different compilation config. Register its
        # boundary too, even after the process-wide owner hook is installed.
        _register_compile_boundary()
    if _audit["enabled"]:
        if _audit["mode"] != mode:
            raise RuntimeError("QSA fusion mode cannot change after graph creation")
        return
    from vllm.models.qwen4_exp.amd import qsa
    original_impl = qsa.Qwen4ExpQSAImpl.forward
    original_owner = qsa.Qwen4ExpQSAAttention.forward
    source = textwrap.dedent(inspect.getsource(original_impl))
    _audit.update(mode=mode, original_impl_sha256=hashlib.sha256(source.encode()).hexdigest())
    if mode == "clear":
        from .low_latency_qsa_clear_candidate import make_candidate
        qsa.Qwen4ExpQSAImpl.forward = make_candidate(original_impl)
    else:
        from vllm.utils.torch_utils import LayerNameType, direct_register_custom_op
        from .low_latency_qsa_launch_combo_candidate import make_combination
        attention = make_combination(original_impl)
        qsa.Qwen4ExpQSAAttention._hcu_run_qsa_gated = make_owner_run(
            qsa.Qwen4ExpQSAAttention._run_qsa, attention)

        def gated_with_output(
            hidden_states: torch.Tensor, positions: torch.Tensor,
            query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
            output: torch.Tensor, gate: torch.Tensor, layer_name: LayerNameType,
        ) -> None:
            layer = qsa.get_forward_context().no_compile_layers[qsa._resolve_layer_name(layer_name)]
            if not isinstance(layer, qsa.Qwen4ExpQSAAttention):
                raise TypeError("gated QSA op requires the platform QSA owner")
            profile = (tuple(query.shape), tuple(query.stride()), tuple(gate.stride()))
            entry = _audit["profiles"].setdefault(profile, {
                "query_shape": list(query.shape), "query_stride": list(query.stride()),
                "gate_stride": list(gate.stride()), "calls": 0})
            entry["calls"] += 1
            layer._hcu_run_qsa_gated(hidden_states, positions, query, key, value,
                                     output, gate=gate)

        def fake(hidden_states, positions, query, key, value, output, gate, layer_name):
            return None

        direct_register_custom_op(
            op_name="hcu_qwen4_qsa_gated_with_output", op_func=gated_with_output,
            mutates_args=["output"], fake_impl=fake)

        def prepare_gated_with_output(
            hidden_states: torch.Tensor, positions: torch.Tensor,
            qkv: torch.Tensor, output: torch.Tensor, gate: torch.Tensor,
            layer_name: LayerNameType,
        ) -> None:
            layer = qsa.get_forward_context().no_compile_layers[qsa._resolve_layer_name(layer_name)]
            if not isinstance(layer, qsa.Qwen4ExpQSAAttention):
                raise TypeError("gated QSA prepare op requires the platform QSA owner")
            profile = ("fused_prepare", tuple(output.shape), tuple(output.stride()), tuple(gate.stride()))
            entry = _audit["profiles"].setdefault(profile, {
                "owner_path": "fused_prepare", "query_shape": list(output.shape),
                "query_stride": list(output.stride()), "gate_stride": list(gate.stride()),
                "calls": 0})
            entry["calls"] += 1
            # The original indexer prepares Q/K/V and writes gate before the
            # replaced attention call. Keep that complete transaction intact.
            layer._hcu_run_qsa_gated(hidden_states, positions, None, None, None,
                                     output, qkv=qkv, gate=gate)

        def fake_prepare(hidden_states, positions, qkv, output, gate, layer_name):
            return None

        direct_register_custom_op(
            op_name="hcu_qwen4_qsa_prepare_gated_with_output",
            op_func=prepare_gated_with_output,
            mutates_args=["output", "gate"], fake_impl=fake_prepare)

        @wraps(original_owner)
        def forward(self, positions, hidden_states):
            supported = (
                hidden_states.dtype == torch.bfloat16 and hidden_states.is_cuda
                and self.attn_output_gate
                and self.impl.octave_fmt is None
                and self.num_heads == 16 and self.num_kv_heads == 2 and self.head_dim == 256
                and self.topk_indices_buffer.ndim == 2
                and self.topk_indices_buffer.shape[1] in (2050, 2051)
                and self.topk_indices_buffer.dtype == torch.int32
            )
            if not supported:
                return original_owner(self, positions, hidden_states)
            # Keep shape dispatch inside the opaque op. A Python <=4 branch
            # here would specialize a graph spanning prefill and decode sizes.
            # make_combination retains the original attention for larger rows
            # and applies the same FP32 sigmoid as the compiled outer gate.
            qkv, _ = self.qkv_proj(hidden_states)
            rows = hidden_states.shape[0]
            if self.use_fused_qsa_prepare:
                output = qkv.new_empty(rows, self.num_heads, self.head_dim)
                gate = torch.empty_like(output)
                torch.ops.vllm.hcu_qwen4_qsa_prepare_gated_with_output(
                    hidden_states, positions, qkv, output, gate,
                    qsa._encode_layer_name(self.layer_name))
                result, _ = self.o_proj(output.view(rows, -1))
                return result
            q, k, v, gate = self._project_qkv_gate(qkv, positions)
            query = q.view(rows, self.num_heads, self.head_dim)
            key = k.view(rows, self.num_kv_heads, self.head_dim)
            value = v.view(rows, self.num_kv_heads, self.head_dim)
            output = torch.empty_like(query)
            assert gate is not None
            torch.ops.vllm.hcu_qwen4_qsa_gated_with_output(
                hidden_states, positions, query, key, value, output,
                gate.view(rows, self.num_heads, self.head_dim),
                qsa._encode_layer_name(self.layer_name))
            result, _ = self.o_proj(output.view(rows, -1))
            return result

        qsa.Qwen4ExpQSAAttention.forward = forward
    _audit["enabled"] = True
    from vllm.logger import init_logger
    init_logger("vllm.hcu_qwen4").info("Enabled QSA launch reduction: %s", mode)
