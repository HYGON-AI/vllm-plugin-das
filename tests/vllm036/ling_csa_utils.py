# SPDX-License-Identifier: Apache-2.0
"""Exercise installed Ling hooks without leaking changes to Core classes."""

from types import SimpleNamespace


def bind_ling(monkeypatch, module):
    from hcu_vllm_das.models.ling_csa import registration

    # The portable lane disables Adapter startup. Capture the actual registration
    # callbacks and bind only the module under test, including its Core methods.
    hooks = {}
    with monkeypatch.context() as patch:
        patch.setattr(registration.post_import, "on_module_loaded", hooks.__setitem__)
        registration.install()
    local = SimpleNamespace(**vars(module))
    if hooks[module.__name__] is registration._bind_config:
        # Subclassing a Transformers config can synthesize a new constructor.
        # Use the original callable and let pytest restore it after the test.
        cls = module.BailingMoeV3TextConfig
        monkeypatch.setattr(cls, "__init__", cls.__init__)
    else:
        for name in ("BailingMoeV3KimiDeltaAttention", "BailingMoeV3ForCausalLM",
                     "BailingMoeV3MLAAttention"):
            setattr(local, name, type(name, (getattr(module, name),), {}))
    hooks[module.__name__](local)
    return local
