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
