# SPDX-License-Identifier: Apache-2.0
"""Explicit, read-only memory audit for Kimi service validation.

Loaded only through --worker-extension-cls. The memory audit copies no tensor data.
Logit capture is a separate, explicit diagnostic that copies one score row.
"""
from __future__ import annotations

import collections
import json
import os
from pathlib import Path


class KimiCapacityAuditWorker:
    def get_kimi_capacity_audit(self):
        import torch

        runner = self.model_runner
        rank = self.rank
        dp = self.vllm_config.parallel_config.data_parallel_rank
        result = {"rank": rank, "dp": dp, "pid": os.getpid()}
        free, total = torch.cuda.mem_get_info()
        result["device"] = {"free_bytes": free, "total_bytes": total,
                            "allocated_bytes": torch.cuda.memory_allocated(),
                            "reserved_bytes": torch.cuda.memory_reserved()}
        result["kv_num_blocks"] = runner.kv_cache_config.num_blocks
        result["kv_groups"] = len(runner.kv_cache_config.kv_cache_groups)
        result["kv_group_specs"] = [
            {"layers": list(g.layer_names), "type": type(g.kv_cache_spec).__name__,
             "page_bytes": g.kv_cache_spec.page_size_bytes,
             "block_size": g.kv_cache_spec.block_size,
             "speculative_blocks": getattr(g.kv_cache_spec, "num_speculative_blocks", None),
             "max_request_bytes": g.kv_cache_spec.max_memory_usage_bytes(self.vllm_config)}
            for g in runner.kv_cache_config.kv_cache_groups]
        result["profile"] = {name: getattr(self, name, None) for name in
                             ("total_consumed", "peak_activation_memory", "cudagraph_memory_estimate")}
        from vllm.distributed import get_tp_group

        comm = get_tp_group().device_communicator
        native = getattr(getattr(comm, "aiter_ar_comm", None), "aiter_ca", None)
        result["sp_aiter_capture_counts"] = dict(
            getattr(native, "_hcu_sp_collective_captures", {})
        )
        result["topk_backend"] = os.environ.get("VLLM_HCU_INDEXER_DECODE_TOPK", "exact")
        result["profiled_kv_bytes"] = getattr(self, "available_kv_cache_memory_bytes", None)
        storage_groups = collections.defaultdict(dict)
        qkv_layers = []
        ll_layers = []
        for name, module in runner.model.named_modules():
            fused = getattr(module, "_hcu_fused_qkv", None)
            if getattr(module, "_hcu_mixed_kda", False) and fused is not None:
                tensors = [*fused]
                for branch in (module.q_proj, module.k_proj, module.v_proj):
                    tensors.extend([branch.weight, branch.weight_scale])
                unique = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                          for t in tensors}
                qkv_layers.append({"name": name, "physical_bytes": sum(unique.values()),
                                   "fused_bytes": sum(t.numel() * t.element_size() for t in fused),
                                   "storage_count": len(unique)})
            quant = getattr(module, "quant_method", None)
            kernel = getattr(quant, "moe_kernel", None)
            if kernel is not None:
                experts = getattr(kernel, "fused_experts", None)
                experts = getattr(experts, "experts", experts)
                if experts is not None and hasattr(experts, "max_num_tokens"):
                    ll_layers.append({"name": name,
                                      "max_num_tokens": experts.max_num_tokens,
                                      "num_dispatchers": experts.num_dispatchers})
        for name, parameter in runner.model.named_parameters():
            storage = parameter.untyped_storage()
            if "block_sparse_moe" in name and "experts" in name and "shared_experts" not in name:
                group = "routed_experts"
            elif "shared_experts" in name:
                group = "shared_experts"
            elif "self_attn" in name:
                group = "attention"
            else:
                group = "other"
            storage_groups[group][storage.data_ptr()] = storage.nbytes()
        result["parameter_storage_bytes"] = {k: sum(v.values()) for k, v in storage_groups.items()}
        result["qkv_layers"] = qkv_layers
        result["qkv_total_physical_bytes"] = sum(x["physical_bytes"] for x in qkv_layers)
        result["qkv_total_fused_bytes"] = sum(x["fused_bytes"] for x in qkv_layers)
        result["ll_layers"] = ll_layers
        result["ll_capacities"] = dict(collections.Counter(
            (x["max_num_tokens"], x["num_dispatchers"]) for x in ll_layers))
        result["ll_capacities"] = {str(k): v for k, v in result["ll_capacities"].items()}
        out = Path("/pod/workspace/topk_investigation_20261128")
        (out / f"fixed_capacity_dp{dp}_rank{rank}.json").write_text(json.dumps(result, indent=2))
        return result

    def set_kimi_validation_mode(self, mode="graphs", profile_steps="0"):
        """Explicit diagnostic RPC; never called by the serving path."""
        from vllm.config import CUDAGraphMode

        if mode not in ("eager", "graphs"):
            raise ValueError(mode)
        runner = self.model_runner
        # Keep the scorer path identical for A/B. The normal eager width
        # optimization reads a GPU scalar and can block with pending DeepEP
        # communication, while auto chooses the grouped scorer only in graphs.
        names = ("VLLM_HCU_INDEXER_EFF_LOGITS_WIDTH", "VLLM_HCU_INDEXER_SPARSE_MASK_SCORER")
        if mode == "eager":
            if not hasattr(self, "_kimi_saved_scorer_env"):
                self._kimi_saved_scorer_env = {name: os.environ.get(name) for name in names}
            os.environ[names[0]] = "0"
            os.environ[names[1]] = "on"
        elif hasattr(self, "_kimi_saved_scorer_env"):
            for name, value in self._kimi_saved_scorer_env.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
        manager = getattr(runner, "cudagraph_manager", None)
        if manager is not None:
            # Runner V2 selects an unpadded NONE descriptor when no captured
            # graph is available. Preserve its real graph objects for restore.
            if not hasattr(self, "_kimi_graphs_captured"):
                self._kimi_graphs_captured = manager._graphs_captured
            manager._graphs_captured = (
                False if mode == "eager" else self._kimi_graphs_captured
            )
        else:
            dispatcher = runner.cudagraph_dispatcher
            saved = getattr(self, "_kimi_saved_dispatch", None)
            if mode == "eager":
                if saved is None:
                    saved = dispatcher.dispatch
                    self._kimi_saved_dispatch = saved
                def dispatch(*args, **kwargs):
                    kwargs["valid_modes"] = {CUDAGraphMode.NONE}
                    return saved(*args, **kwargs)
                dispatcher.dispatch = dispatch
            elif saved is not None:
                dispatcher.dispatch = saved
        # Short device traces are enough to compare the scorer/top-k chain.
        self.profiler_config.torch_profiler_with_stack = False
        self.profiler_config.max_iterations = int(profile_steps)
        self.profiler_config.ignore_frontend = True
        if self.profiler is not None:
            if self.profiler.is_running:
                raise RuntimeError("Stop the current profiler first")
            self.profiler = None
        return {"rank": self.rank, "mode": mode, "profile_steps": int(profile_steps)}

    def set_kimi_topk_backend(self, backend="exact"):
        """A/B only in eager mode: existing captured graphs keep their kernels."""
        if backend not in ("exact", "legacy"):
            raise ValueError(backend)
        os.environ["VLLM_HCU_INDEXER_DECODE_TOPK"] = backend
        return {"rank": self.rank, "backend": backend}

    def capture_kimi_logits_once(self, label="diagnostic"):
        """Capture one real decode row in eager mode; never part of normal serve."""
        import torch
        from vllm_hcu.v1.attention.ops import rocm_aiter_mla_sparse as sparse
        from vllm_hcu.platforms import envs as henvs

        if not label.replace("_", "").isalnum():
            raise ValueError("Use an alphanumeric diagnostic label")
        if getattr(self, "_kimi_logits_capture_armed", False):
            raise RuntimeError("A logit capture is already armed")
        original = sparse._lightop_topk_indices_decode
        self._kimi_logits_capture_armed = True
        def capture(logits, lengths, next_n, indices, k):
            original(logits, lengths, next_n, indices, k)
            if torch.cuda.is_current_stream_capturing() or next_n != 1:
                return
            length = int(lengths.reshape(-1)[0].item())
            if length < 1024:
                return
            sparse._lightop_topk_indices_decode = original
            self._kimi_logits_capture_armed = False
            scores = logits[0, :length].detach().cpu()
            selected = indices[0].detach().cpu().long()
            values, counts = torch.unique(scores, return_counts=True)
            finite = torch.isfinite(scores)
            report = {"rank": self.rank, "dp": self.vllm_config.parallel_config.data_parallel_rank,
                      "length": length, "width": logits.shape[1], "rows": logits.shape[0],
                      "topk": k, "selected_unique": int(selected.unique().numel()),
                      "effective_topk_policy": henvs.indexer_decode_topk(),
                      "unique_scores": values.numel(), "largest_tie": int(counts.max()),
                      "nonfinite": int((~finite).sum()), "min": float(scores.min()),
                      "max": float(scores.max()), "backend": os.environ.get("VLLM_HCU_INDEXER_DECODE_TOPK", "exact")}
            if bool(finite.all()) and bool(((selected >= 0) & (selected < length)).all()):
                expected = scores.topk(k).values.sort().values
                actual = scores[selected].sort().values
                report["selected_score_mismatches"] = int((actual != expected).sum())
                report["selected_score_max_error"] = float((actual - expected).abs().max())
            out = Path("/pod/workspace/topk_investigation_20261128")
            (out / f"{label}_logits_dp{report['dp']}_rank{self.rank}.json").write_text(json.dumps(report, indent=2))
            torch.save({"scores": scores, "indices": selected, "topk": k, "length": length},
                       out / f"{label}_logits_dp{report['dp']}_rank{self.rank}.pt")
        sparse._lightop_topk_indices_decode = capture
        return {"rank": self.rank, "capture_armed": True}
