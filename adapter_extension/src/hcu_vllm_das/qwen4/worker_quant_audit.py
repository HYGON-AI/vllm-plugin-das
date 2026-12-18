# SPDX-License-Identifier: Apache-2.0
"""Read-only worker RPC evidence for Qwen4 quantized model execution."""

from collections import Counter


class QuantizationAuditWorker:

    def qwen4_kv_capacity(self, prompt_tokens=8192, output_tokens=1024):
        """Describe rank-local cache pools without touching model/cache tensors."""
        import torch
        from vllm.distributed import get_tp_group
        from .cache_capacity import describe_cache_capacity

        runner = self.model_runner
        report = describe_cache_capacity(
            self.vllm_config, runner.kv_cache_config,
            prompt_tokens, output_tokens,
        )
        report["tp_rank"] = get_tp_group().rank_in_group
        report["torch_allocated_bytes"] = torch.cuda.memory_allocated()
        report["torch_reserved_bytes"] = torch.cuda.memory_reserved()
        report["engram_cpu_offload"] = bool(
            self.vllm_config.engram_config.cpu_offload)
        report["enforce_eager"] = self.vllm_config.model_config.enforce_eager
        manager = getattr(runner, "cudagraph_manager", None)
        report["cudagraph_mode"] = str(self.vllm_config.compilation_config.cudagraph_mode)
        report["capture_complete"] = bool(getattr(manager, "_graphs_captured", False))
        report["captured_graph_count"] = len(getattr(manager, "graphs", {}))
        import os
        report["gfx936_qsa_profile"] = os.getenv("HCU_QWEN4_GFX936_QSA_PROFILE", "0")
        report["gfx936_tp2_head"] = os.getenv("HCU_QWEN4_GFX936_TP2_HEAD", "0")
        return report

    def qwen4_target_draft_pairs_export(self):
        from .low_latency_target_draft_pair_diagnostic import export
        return export()

    def qwen4_qsa_indices_snapshot(self, directory, target_rows=3, draft_rows=1):
        from .low_latency_qsa_selection_overlap import snapshot
        return snapshot(self, directory, target_rows, draft_rows)

    def qwen4_draft_cascade_audit(self):
        from .low_latency_draft_cascade import audit
        return audit()

    def qwen4_draft_vocab_audit(self):
        from .low_latency_draft_vocab import audit
        return audit()

    def qwen4_draft_int4_audit(self):
        from .low_latency_draft_int4 import audit
        return audit()

    def qwen4_draft_head_input_snapshot(self, directory):
        from .low_latency_draft_int4 import snapshot
        return snapshot(directory)

    def qwen4_certified_head_audit(self):
        from .low_latency_head_certified import audit
        return audit()

    def qwen4_quant_ba_audit(self):
        from .low_latency_quant_ba import audit
        return audit()

    def qwen4_int8_head_audit(self):
        import os
        models=[('target',self.model_runner.get_model())]
        draft=self.model_runner.get_draft_model()
        if draft is not None:models.append(('draft',draft))
        heads=[]
        for scope,model in models:
            for name,module in model.named_modules():
                head=getattr(module,'lm_head',None)
                if head is None or getattr(module,'logits_processor',None) is None:continue
                tensors={}
                for attr in ['weight','_hcu_head_int8_weight','_hcu_head_int8_scale']:
                    t=getattr(head,attr,None)
                    if t is not None:tensors[attr]=dict(dtype=str(t.dtype),shape=list(t.shape),stride=list(t.stride()),device=str(t.device),data_ptr=t.data_ptr())
                heads.append(dict(scope=scope,name=name,method=type(head.quant_method).__name__,head_id=id(head),tensors=tensors))
        return dict(enabled=os.getenv('HCU_QWEN4_INT8_LM_HEAD','0')!='0',mode=os.getenv('HCU_QWEN4_INT8_LM_HEAD','0'),heads=heads)

    def qwen4_moe_dual_quant_audit(self):
        from .low_latency_moe_dual_quant import audit
        return audit()

    def qwen4_quantization_audit(self):
        runner = self.model_runner
        models = [("target", runner.get_model())]
        get_draft = getattr(runner, "get_draft_model", None)
        if callable(get_draft) and (draft := get_draft()) is not None:
            models.append(("draft", draft))
        reports = {}
        for scope, model in models:
            counts = Counter()
            modules = []
            for name, layer in model.named_modules():
                method = getattr(layer, "quant_method", None)
                tensors = {}
                for attr in (
                    "weight",
                    "weight_scale",
                    "w13_weight",
                    "w2_weight",
                    "w13_weight_scale",
                    "w2_weight_scale",
                ):
                    tensor = getattr(layer, attr, None)
                    if tensor is not None and hasattr(tensor, "dtype"):
                        tensors[attr] = {
                            "dtype": str(tensor.dtype),
                            "shape": list(tensor.shape),
                            "stride": list(tensor.stride()),
                            "device": str(tensor.device),
                        }
                if method is not None and tensors:
                    method_name = type(method).__module__ + "." + type(method).__name__
                    counts[method_name] += 1
                    scheme = getattr(layer, "scheme", None)
                    kernel = getattr(scheme, "kernel", None)
                    backend = getattr(method, "int8_backend", None)
                    modules.append(
                        {
                            "name": name,
                            "method": method_name,
                            "scheme": type(scheme).__name__,
                            "linear_kernel": type(kernel).__name__,
                            "eager_metadata": getattr(kernel, "_eager_metadata", None),
                            "moe_backend": str(backend),
                            "tensors": tensors,
                        }
                    )
            reports[scope] = {"methods": dict(counts), "modules": modules}
        return {
            "quantization": self.vllm_config.model_config.quantization,
            "model": self.vllm_config.model_config.model,
            "models": reports,
        }

    def qwen4_shared_stream_audit(self):
        import torch
        from vllm import envs
        runner = self.model_runner
        models = [("target", runner.get_model())]
        draft = runner.get_draft_model()
        if draft is not None:
            models.append(("draft", draft))
        reports = {}
        for scope, model in models:
            modules = []
            for name, layer in model.named_modules():
                if type(layer).__name__ != "SharedExperts":
                    continue
                x = torch.empty((1, 2048), device=self.device, dtype=torch.bfloat16)
                order = layer._determine_shared_experts_order(x)
                modules.append({"name": name, "order": order.name,
                                "stream": None if layer._stream is None else layer._stream.cuda_stream,
                                "mk_internal_overlap": layer._mk_can_overlap_shared_experts(),
                                "disabled_by_contract": layer._disable_shared_experts_overlap})
            reports[scope] = modules
        return {"disabled_by_env": envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM,
                "token_threshold": envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD,
                "models": reports}


    def qwen4_runtime_configuration(self):
        """Read resolved scheduling, precision, and cache metadata without GPU work."""
        config = self.vllm_config
        heads = []
        models = [("target", self.model_runner.get_model())]
        draft = self.model_runner.get_draft_model()
        if draft is not None:
            models.append(("draft", draft))
        for scope, model in models:
            for name, module in model.named_modules():
                processor = getattr(module, "logits_processor", None)
                head = getattr(module, "lm_head", None)
                if processor is not None and head is not None:
                    heads.append({"scope": scope, "name": name,
                                  "weight_dtype": str(head.weight.dtype),
                                  "logits_dtype": str(processor.head_dtype),
                                  "skinny_fp32_hook": bool(getattr(processor._apply_head, "_hcu_fp32_logits", False))})
        caches = []
        for name, module in self.model_runner.get_model().named_modules():
            kind = type(module).__name__
            if kind not in {"Qwen4ExpQSAAttention", "QSARawKeyCache", "QSACompressedKeyCache"}:
                continue
            tensor = getattr(module, "kv_cache", None)
            caches.append({
                "name": name, "kind": kind,
                "configured_dtype": str(getattr(module, "kv_cache_dtype", getattr(module, "dtype", None))),
                "actual_dtype": str(getattr(tensor, "dtype", None)),
                "shape": list(tensor.shape) if hasattr(tensor, "shape") else None,
                "stride": list(tensor.stride()) if hasattr(tensor, "stride") else None,
            })
        import sys
        speculator = getattr(self.model_runner, "speculator", None)
        draft_decode = None if speculator is None else {
            "class": type(speculator).__name__,
            "supports_decode_metadata_update": bool(getattr(speculator, "supports_decode_metadata_update", False)),
            "can_reuse_target_attn_metadata": bool(getattr(speculator, "can_reuse_target_attn_metadata", False)),
            "use_local_argmax_reduction": bool(getattr(speculator, "use_local_argmax_reduction", False)),
            "use_draft_logits": bool(getattr(speculator, "use_draft_logits", False)),
            "share_mtp_topk_indices": bool(getattr(speculator, "share_mtp_topk_indices", False)),
            "decode_graph_manager": type(getattr(speculator, "decode_cudagraph_manager", None)).__name__,
            "prefill_graph_manager": type(getattr(speculator, "prefill_cudagraph_manager", None)).__name__,
            "advance_draft_positions": getattr(speculator, "advance_draft_positions", None),
        }
        from vllm.distributed import get_tp_group
        communicator = get_tp_group().device_communicator
        communication = {"class": type(communicator).__name__}
        for key in ("use_custom_allreduce", "use_aiter_allreduce"):
            communication[key] = bool(getattr(communicator, key, False))
        for key in ("aiter_ar_comm", "ca_comm", "qr_comm", "pynccl_comm"):
            backend = getattr(communicator, key, None)
            communication[key] = None if backend is None else {
                "class": type(backend).__name__,
                "disabled": bool(getattr(backend, "disabled", True)),
            }
        if draft_decode is not None:
            manager = getattr(speculator, "decode_cudagraph_manager", None)
            draft_decode["capture_complete"] = bool(getattr(manager, "_graphs_captured", False))
            draft_decode["captured_graph_count"] = len(getattr(manager, "graphs", {}))
        return {
            "communication": communication,
            "gfx936_qsa_indexer_buckets": (
                sys.modules["hcu_vllm_das.qwen4.low_latency_gfx936_qsa_indexer"].audit()
                if "hcu_vllm_das.qwen4.low_latency_gfx936_qsa_indexer" in sys.modules else None
            ),
            "gfx936_qsa_precomputed_bounds": (
                sys.modules["hcu_vllm_das.qwen4.low_latency_gfx936_qsa_prefill"].precomputed_bounds_audit()
                if "hcu_vllm_das.qwen4.low_latency_gfx936_qsa_prefill" in sys.modules else None
            ),
            "gfx936_qsa_flash_attention": (
                sys.modules["hcu_vllm_das.qwen4.low_latency_gfx936_qsa_flash_attn"].audit()
                if "hcu_vllm_das.qwen4.low_latency_gfx936_qsa_flash_attn" in sys.modules else None
            ),
            "gfx936_gdn_output": (
                sys.modules["hcu_vllm_das.qwen4.low_latency_gfx936_gdn_output"].audit()
                if "hcu_vllm_das.qwen4.low_latency_gfx936_gdn_output" in sys.modules else None
            ),
            "gfx936_hc_prefill": (
                sys.modules["hcu_vllm_das.qwen4.low_latency_gfx936_hc_prefill"].audit()
                if "hcu_vllm_das.qwen4.low_latency_gfx936_hc_prefill" in sys.modules else None
            ),
            "gfx936_qsa_const_split": (
                sys.modules["hcu_vllm_das.qwen4.low_latency_gfx936_qsa_prefill"].const_split_audit()
                if "hcu_vllm_das.qwen4.low_latency_gfx936_qsa_prefill" in sys.modules else None
            ),
            "gfx936_int8_dense": (
                sys.modules["hcu_vllm_das.qwen4.low_latency_gfx936_int8_dense"].audit()
                if "hcu_vllm_das.qwen4.low_latency_gfx936_int8_dense" in sys.modules else None
            ),
            "gfx936_int8_dense_modules": sum(
                type(getattr(getattr(layer, "scheme", None), "kernel", None)).__name__
                == "Gfx936DecodeInt8Kernel"
                for _, model in models for layer in model.modules()
            ),
            "gfx936_bf16_head_dispatch": (
                sys.modules["hcu_vllm_das.qwen4.low_latency_gfx936_head"].audit()
                if "hcu_vllm_das.qwen4.low_latency_gfx936_head" in sys.modules else None
            ),
            "gfx936_bf16_head_modules": sum(
                bool(getattr(layer, "_hcu_gfx936_bf16_head_buckets", False))
                for _, model in models for layer in model.modules()
            ),
            "gfx936_hc_dispatch": (
                sys.modules["hcu_vllm_das.qwen4.low_latency_gfx936_hc"].audit()
                if "hcu_vllm_das.qwen4.low_latency_gfx936_hc" in sys.modules else None
            ),
            "gfx936_hc_fusion_modules": sum(
                bool(getattr(layer, "_hcu_gfx936_hc_fusion", False))
                for _, model in models for layer in model.modules()
            ),
            "gfx936_shared_silu_modules": sum(
                hasattr(layer, "_hcu_shared_silu_original")
                for _, model in models for layer in model.modules()
            ),
            "draft_decode": draft_decode,
            "decode_fusions": {
                "dense_int8": sum(
                    type(getattr(getattr(layer, "scheme", None), "kernel", None)).__name__
                    in {"Qwen4DecodeInt8Kernel", "Qwen4SharedDownKernel"}
                    for _, model in models for _, layer in model.named_modules()
                ),
                "shared_experts": sum(
                    hasattr(layer, "_hcu_original_shared_forward")
                    for _, model in models for _, layer in model.named_modules()
                ),
                "hyperconnections": sum(
                    hasattr(layer, "_hcu_original_mix")
                    for _, model in models for _, layer in model.named_modules()
                ),
                "packed_w4a8_blocks": sum(
                    hasattr(layer, "_hcu_original_w4a8_forward")
                    for _, model in models for _, layer in model.named_modules()
                ),
            },
            "hc_down_m3_warps": 2 if getattr(
                sys.modules.get("hcu_vllm_das.qwen4.low_latency_w8a8_hc"),
                "_w4a8_down_2warps", False) else 4,
            "speculative_method": config.speculative_config.method,
            "periodic_runtime_modules_loaded": sorted(name for name in sys.modules if name.startswith("hcu_vllm_das.qwen4.periodic_")),
            "async_scheduling": config.scheduler_config.async_scheduling,
            "main_kv_dtype": config.cache_config.cache_dtype,
            "head_dtype": str(config.model_config.head_dtype),
            "heads": heads,
            "block_size": config.cache_config.block_size,
            "effective_attention_block_size": config.cache_config.effective_attention_block_size,
            "indexer_kv_dtype": config.attention_config.indexer_kv_dtype,
            "weight_quantization": config.model_config.quantization,
            "num_speculative_tokens": config.num_speculative_tokens,
            "caches": caches,
        }

    def qwen4_qsa_live_validation(self):
        from .low_latency_qsa_headpack_native import validate_live
        return validate_live()

    def qwen4_qsa_launch_audit(self):
        from .low_latency_qsa import qsa_launch_audit
        return qsa_launch_audit()

    def qwen4_qkv_conv_audit(self):
        from .low_latency_qkv_conv import audit
        return audit()

    def qwen4_ple_storage_audit(self):
        """Read PLE table placement; never launch kernels or alter storage."""
        tables = []
        for name, layer in self.model_runner.get_model().named_modules():
            if type(layer).__name__ not in {
                "Qwen4ExpPLEPinnedHostEmbedding", "Qwen4ExpPLEDeviceEmbedding"
            }:
                continue
            tensors = {}
            for attr in ("weight", "weight_scale"):
                value = getattr(layer, attr, None)
                if value is not None:
                    tensors[attr] = dict(device=str(value.device), dtype=str(value.dtype),
                        shape=list(value.shape), bytes=value.numel()*value.element_size(),
                        pinned=value.is_pinned())
            tables.append(dict(name=name, kind=type(layer).__name__, tensors=tensors))
        config = self.vllm_config.engram_config
        return dict(cpu_offload=None if config is None else config.cpu_offload,
                    tables=tables, bytes=sum(t["bytes"] for row in tables for t in row["tensors"].values()))

    def qwen4_moe_route_capture_reset(self):
        from .real_moe_route_diagnostic import reset
        return reset()

    def qwen4_moe_route_capture_export(self, directory):
        from .real_moe_route_diagnostic import export
        return export(directory)

    def qwen4_greedy_rejection_audit(self):
        from .low_latency_greedy_rejection import audit
        return audit()

    def qwen4_draft_counts_audit(self):
        from .low_latency_draft_counts import audit
        return audit()


    def qwen4_input_prep_fusion_audit(self):
        from .low_latency_input_prep import audit
        return audit()

    def qwen4_step_metadata_fusion_audit(self):
        from .low_latency_step_metadata import audit
        return audit()

    def qwen4_mtp_compatibility_audit(self):
        from .compat033_mtp_audit import audit
        return audit(self)

    def qwen4_draft_vocab_recapture(self, limit):
        from .compat033_draft_controls import configure_and_recapture
        return configure_and_recapture(self, limit)
