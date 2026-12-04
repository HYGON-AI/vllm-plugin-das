# SPDX-License-Identifier: Apache-2.0
"""Read-only worker RPC evidence for Qwen4 quantized model execution."""

from collections import Counter


class QuantizationAuditWorker:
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
