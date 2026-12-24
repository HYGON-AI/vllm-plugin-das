"""Isolated experimental V2 integration, active only for this explicit proposer."""

import importlib.machinery
import sys
from typing import ClassVar


def active(c):
    s = c.speculative_config
    return (
        s is not None
        and s.method == "custom_class"
        and s.model == "dbridge.DSpine2"
        and s.num_speculative_tokens == 7
    )


def config_ready(m):
    original = m.VllmConfig._get_v2_model_runner_unsupported_features

    def checked(self):
        issues = original(self)
        if active(self):
            issues = [i for i in issues if i != "speculative method 'custom_class'"]
        return issues

    m.VllmConfig._get_v2_model_runner_unsupported_features = checked


def qwen_ready(m):
    from copy import copy

    cls = m.Qwen4ExpForConditionalGenerationConfig
    old = cls.verify_and_update_config

    def verify(c):
        if not active(c):
            return old(c)
        # Same seven linear, target-verified ids. Keep the target's
        # PLE/QSA and MRoPE checks in place. No n-gram token generator.
        view = copy(c)
        view.speculative_config = copy(c.speculative_config)
        view.speculative_config.method = "ngram_gpu"
        return old(view)

    cls.verify_and_update_config = staticmethod(verify)


def runner_ready(m):
    normal = m.init_speculator

    def init(c, device, rs):
        if active(c):
            import dbridge

            return dbridge.DSpine2(c, device, rs)
        return normal(c, device, rs)

    m.init_speculator = init
    old = m.GPUModelRunner.load_model

    def load(self, *args, **kwargs):
        result = old(self, *args, **kwargs)
        if active(self.vllm_config):
            self.speculator.bind(self)
        return result

    m.GPUModelRunner.load_model = load


class Install:
    callbacks: ClassVar = {
        "vllm.config.vllm": config_ready,
        "vllm.model_executor.models.config": qwen_ready,
        "vllm.v1.worker.gpu.model_runner": runner_ready,
    }

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.callbacks:
            return
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return None
        cb = self.callbacks[fullname]
        exec_orig = spec.loader.exec_module

        def run(m):
            exec_orig(m)
            cb(m)

        spec.loader.exec_module = run
        return spec


if __name__ in ("__main__", "__mp_main__"):
    sys.meta_path.insert(0, Install())
if __name__ == "__main__":
    from vllm.entrypoints.cli.main import main

    main()
