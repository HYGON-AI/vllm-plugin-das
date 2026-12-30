# SPDX-License-Identifier: Apache-2.0
"""EP8 DFly5 experiment. Keep the existing LL kernel for any unqualified layer."""

import shutil
import sys
from pathlib import Path

from stage_d8_peer import LIB, OWNER, ROOT, change, checked


def route(code):
    # The vendor compare reduces the worst rank before testing its tolerance.
    # Only recover the named accuracy failure. A transport or packing error is fatal.
    return change(
        code,
        """        if getattr(self, '_runner_owned', False):
            from .deepep1536_phase import is_active, mask_graph_inputs""",
        """        mega = self._d8mega
        if not hasattr(self, '_verified_backend'):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('EP8 qualification must precede graph capture')
            ep = self.moe.moe_parallel_config.ep_rank
            plan = torch.arange(512, dtype=torch.long, device=x.device)
            try:
                mega.verify(lambda z, i, w: self._reference(layer, z, w, i), plan=plan)
            except RuntimeError as failure:
                if str(failure) != 'real checkpoint MegaMoE versus DeepEP error exceeds the numerical gate':
                    raise
                self._verified_backend = 'deepep'
            else:
                if not mega.logged:
                    raise RuntimeError('Missing mapped and split64 verification')
                self._verified_backend = 'mls'
                self._identity = plan
            print('QUALIFIED_EP8', ep, getattr(layer, 'layer_name', '?'), self._verified_backend, flush=True)
        if self._verified_backend == 'mls' and getattr(self, '_runner_owned', False):
            active = getattr(self, '_active_mask', None)
            if active is not None and 0 < x.shape[0] <= self._capacity:
                rows = active.expand(x.shape[0], 1)
                return mega.run(x, topk_ids, topk_weights, wire=(rows, self._identity))
        if getattr(self, '_runner_owned', False):
            from .deepep1536_phase import is_active, mask_graph_inputs""",
    )


def build(work):
    src = work / "d8peer_mls"
    dst = work / "d8verified"

    def read(name, sha):
        return checked(src / ROOT / name, sha).decode()

    owner = route(
        read(OWNER, "b771b303647e96a30705c19980f01488dc92750913a7403b5d7fff5790aa3a8d")
    )
    owner = change(
        owner,
        """        mega = self._d8mega
        if not mega.logged:
            mega.verify(lambda z, i, w: self._reference(layer, z, w, i))
        return mega.run(x, topk_ids, topk_weights)""",
        """        if self._verified_backend == 'deepep':
            return self._reference(layer, x, topk_weights, topk_ids)
        return mega.run(x, topk_ids, topk_weights)""",
    )
    owner = change(
        owner,
        "self._fused_dispatch = ranks == 16 and _fused_dispatch_enabled(get_current_vllm_config_or_none())",
        "self._fused_dispatch = ranks == 8 and parallel.dp_size == 8 and capacity == 128",
    )
    module = change(
        (src / ROOT / "d8mega.py").read_text(), str(src / LIB), str(dst / LIB)
    )
    swa = change(
        read(
            "swa.py", "07a442e3f17dcfc7fd43d8acb3bbbf0647f16ab7dac42b3fe4fb91dbc1267837"
        ),
        "def _fused_swa_enabled(config):",
        """def _fused_swa_enabled(config):
    if config is not None and (config.additional_config or {}).get('hy4_decode_ep8_trial'):
        p = config.parallel_config
        if (p.data_parallel_size == 8 and p.enable_expert_parallel
                and p.tensor_parallel_size == p.prefill_context_parallel_size == 1
                and config.cache_config.cache_dtype == 'fp8_ds_mla'
                and getattr(config.speculative_config, 'method', None) == 'dfly'
                and is_hcu_platform()):
            return True""",
    )
    backend = change(
        read(
            "sparse_backend.py",
            "a134b93aae4a23d36b6c23b4799a5b0e3eee3ae4e401cac548571c4659adae7b",
        ),
        '        p8 = small_producer(config)\n        if not (\n            (extra.get("hy4_flash_supernode16") is True or p8)',
        """        if (not pcp and extra.get('hy4_decode_ep8_trial') is True
                and p.data_parallel_size == 8 and p.enable_expert_parallel
                and p.tensor_parallel_size == p.pipeline_parallel_size == 1
                and p.prefill_context_parallel_size == p.decode_context_parallel_size == 1
                and config.attention_config.hisparse_config is None
                and self.kv_cache_dtype == "fp8_ds_mla"
                and getattr(self._hcu_ops, 'source', None) == 'flash_mla.flash_mla_interface'
                and getattr(config.speculative_config, 'method', None) == 'dfly'
                and getattr(config.speculative_config, 'num_speculative_tokens', None) == 5):
            self._hcu_d_h32 = self.num_heads == 32
            self._hcu_d_swa_k512 = self.num_heads == 64
            return
        p8 = small_producer(config)
        if not (
            (extra.get("hy4_flash_supernode16") is True or p8)""",
    )
    changes = {
        OWNER: owner,
        "d8mega.py": module,
        "swa.py": swa,
        "sparse_backend.py": backend,
    }
    for name, code in changes.items():
        compile(code, name, "exec")
    shutil.copytree(src, dst, symlinks=True)
    for name, code in changes.items():
        (dst / ROOT / name).write_text(code)
    launch = change((work / "god8peer60.sh").read_text(), "d8peer_mls", "d8verified")
    launch = change(launch, "ep60_candidate.py", "epq256_candidate.py")
    launch = change(
        launch,
        "env DG_MEGA_PEER_MEMORY",
        "env HCU_HY4_FLASH_TUNE_IHC_PRE=1 HCU_HY4_FLASH_FAST_TEXT_MROPE=1 DG_MEGA_PEER_MEMORY",
    )
    (work / "god8verified.sh").open("x").write(launch)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
