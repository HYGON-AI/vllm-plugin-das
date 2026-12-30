# SPDX-License-Identifier: Apache-2.0
"""Fit the previously tested two-stage iHC chain to D-only EP8 Engram."""

import argparse
from pathlib import Path

from ep8_variant import create
from stage_cross_ihc import NEW
from stage_d8_peer import change, checked
from stage_ihc import CHAIN, CORE, rms_chain

MODEL = "68c79e3dc11a79a6b5f7d128c03a1bc5878ef6e964e3fa29337a2d7398a17a6e"
BACKEND = "0d05fe8a0b5a34d3e81f6e00bee73add6e8c90ed3a619235b1aaf8d146e49d81"
OLD = """        for index, layer in enumerate(self.layers):
            if index in hash_indices:
                hidden = layer.hc_attn_layer.prepare_input(hidden)
                h = hash_indices[index]
                if ep_rows is None:
                    hidden = layer.engram_layer(hidden, hashes[h])
                else:
                    hidden = layer.engram_layer(hidden, hashes[h], ep_rows[h])
            hidden, _ = layer(positions, hidden, None)
        return self.norm(self.hc_head(hidden))"""
FUSED = change(
    NEW,
    "                    hidden = layer.engram_layer(hidden, hashes[hash_indices[index]])",
    """                    h = hash_indices[index]
                    if ep_rows is None:
                        hidden = layer.engram_layer(hidden, hashes[h])
                    else:
                        hidden = layer.engram_layer(hidden, hashes[h], ep_rows[h])""",
)
INIT = """
        from .flash_ihc_backend import validate_d8_chain
        validate_d8_chain(vllm_config, self)
"""

VALIDATE = """

def validate_d8_chain(cfg, model):
    from .flash_dp_metadata import supported
    prop = torch.cuda.get_device_properties(torch.cuda.current_device())
    c=model.config
    spec=cfg.speculative_config
    if not (
        supported(cfg) and is_hcu_platform() and prop.gcnArchName.split(":")[0]=="gfx938"
        and prop.multi_processor_count==64 and cfg.model_config.dtype==torch.bfloat16
        and not envs.VLLM_BATCH_INVARIANT and not cfg.lora_config
        and cfg.kv_transfer_config is None and cfg.cache_config.cache_dtype=="fp8_ds_mla"
        and len(model.layers)==42 and model.engram_ep_slots and model.engram_hash is not None
        and len(set(c.engram_layer_ids))==4 and c.hidden_size==3072 and c.hc_mult==4 and c.enable_ihc
        and spec is not None and spec.method=="dfly" and spec.num_speculative_tokens==5
        and spec.rejection_sample_method=="synthetic" and spec.draft_sample_method=="greedy"
        and os.environ.get("HCU_HY4_FLASH_TUNE_IHC_PRE")=="1"
        and os.environ.get("HCU_HY4_FLASH_FUSED_IHC_PRE_NORM","0")=="0"
        and os.environ.get("HY4_EP8_CHAIN")=="2048"
    ):
        raise ValueError("Unexpected EP8 iHC configuration")
    for j,layer in enumerate(model.layers):
        if not (layer.layer_idx==j and layer.enable_ihc):
            raise ValueError("Unexpected layer order")
        for owner,norm in ((layer.hc_attn_layer,layer.input_layernorm),
                           (layer.hc_mlp_layer,layer.post_attention_layernorm)):
            if not (type(owner) is _FlashHCLayer and owner.enable_ihc
                    and owner.hc_pre.hpc_op is None and owner.hc_post.hpc_op is None
                    and owner.hc_pre.layernorm_epsilon==norm.variance_epsilon):
                raise ValueError("Unexpected iHC operator or epsilon")
    print("HY4_EP8_CHAIN_BOUND",os.getpid(),len(model.layers),tuple(c.engram_layer_ids),flush=True)

"""


def model(src):
    entry = "    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:"
    return change(change(src, entry, INIT + "\n" + entry), OLD, FUSED)


def backend(src):
    op = CHAIN.split("def validate_trial(", 1)[0]
    op = change(
        op,
        "    return rounded_chain(",
        """    if torch.cuda.is_current_stream_capturing() and x.shape[0] not in _seen_ep8_chain:
        _seen_ep8_chain.add(x.shape[0])
        print("HY4_EP8_CHAIN_CAPTURE",os.getpid(),x.shape[0],flush=True)
    return rounded_chain(""",
    )
    return src + "\n_seen_ep8_chain = set()\n" + op + VALIDATE


def module(src):
    # Match tuned_pre's six partials and launch width. Preserve the two
    # explicit BF16 roundings in front of the affine.
    return change(
        rms_chain(src),
        '    "_ihc_post_pre_rms_norm_stage2": _ihc_post_pre_rms_norm_stage2,',
        """    "_BLOCK_K": 2048, "_PRE_STAGE1_WARPS": 4,
    "_ihc_post_pre_rms_norm_stage2": _ihc_post_pre_rms_norm_stage2,""",
    )


def cli(s):
    anchor = '    env["HY4_REPLAY_AFFINITY_WAIT_SLOTS"]'
    return change(s, anchor, '    env["HY4_EP8_CHAIN"]="2048"\n' + anchor)


def additions(core):
    source = {k: checked(core / k, pin).decode() for k, pin in CORE.items()}
    return {"_d_rms_chain.py": module(source["amd/triton_ihc.py"])}


PATCHES = {"model.py": (MODEL, model), "flash_ihc_backend.py": (BACKEND, backend)}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", choices=("sm98", "lr98"))
    p.add_argument("core", type=Path)
    a = p.parse_args()
    print(
        create(
            Path.cwd(),
            a.base,
            {"sm98": "cs98", "lr98": "cl98"}[a.base],
            PATCHES,
            additions(a.core.resolve(strict=True)),
            cli,
        )
    )
