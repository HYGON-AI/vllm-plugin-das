# SPDX-License-Identifier: Apache-2.0
"""Launch one Hy4.1 P or D endpoint. D uses synthetic acceptance for pdbench only."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent


@contextmanager
def shared_tables(model, directory):
    owner = dict(socket=str(directory / "owner.sock"), run_id=uuid.uuid4().hex)
    script = (
        HERE.parents[1] / "adapter_extension/src/hcu_vllm_das/models/hy_v4_flash/shared_engram.py"
    )
    env = dict(
        os.environ,
        HIP_VISIBLE_DEVICES="-1",
        CUDA_VISIBLE_DEVICES="-1",
        HCU_ADAPTER_HOST="none",
        VLLM_PLUGINS="none",
        OMP_NUM_THREADS="8",
    )
    proc = subprocess.Popen(
        [
            sys.executable,
            str(script),
            "--model",
            str(model),
            "--socket",
            owner["socket"],
            "--run-id",
            owner["run_id"],
        ],
        env=env,
    )
    try:
        while not Path(owner["socket"]).is_socket():
            if proc.poll() is not None:
                raise RuntimeError(f"Engram owner exited with code {proc.returncode}")
            time.sleep(1)
        yield owner
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()


def make_command(model, config_dir, profile, owner=None):
    p = owner is not None
    env = dict(
        VLLM_HOST_IP="127.0.0.1",
        VLLM_PORT="31557" if p else "31559",
        VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="1800",
        HCU_ADAPTER_HOST="vllm",
        VLLM_PLUGINS="hcu_adapter",
        HCU_ADAPTER_VLLM_REQUIRED_CAPABILITIES="hyv4-flash-model",
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_HCU_USE_CUSTOM_OPS="1",
        NCCL_SOCKET_IFNAME="lo",
        GLOO_SOCKET_IFNAME="lo",
        NCCL_IB_DISABLE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_USE_BREAKABLE_CUDAGRAPH="0",
        HCU_HY41_MIXED_CHANNEL="1",
        TOKENIZERS_PARALLELISM="false",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HCU_VLLM_HY4_HISPARSE="0",
        no_proxy="localhost,127.0.0.1",
        NO_PROXY="localhost,127.0.0.1",
        PYTORCH_ALLOC_CONF="expandable_segments:False",
    )
    env["HY41_NATIVE_EXPERT_INT8"] = "1"
    ac = (
        dict(hyv4_flash_engram_cpu_offload=True, hyv4_flash_engram_shared=owner)
        if p
        else dict(hyv4_flash_engram_cpu_offload=False, hyv4_flash_engram_ep8=True)
    )
    if p:
        env["HY41_STANDALONE_P"] = "1"
        env.update(
            HCU_HY4_FLASH_EXPERIMENTAL_MEGAMOE="1",
            W4A8_HANG_FIX="1",
            DG_W4A8_MLS="0",
            DG_MEGA_PEER_MEMORY="ipc",
        )
        ac["hy4_flash_megamoe"] = True
        for f in [
            "PCP",
            "PCP_LARGE_BUDGET",
            "PCP_EP_HT",
            "HT_PREFILL_GRAPH",
            "PD",
            "PARALLEL_PD",
        ]:
            env["HCU_HY4_FLASH_EXPERIMENTAL_" + f] = "1"
        ac.update(hy4_flash_pcp=True, hy4_flash_pcp_ep_ht=True, hy4_flash_pcp_large_budget=True)
    else:
        env["HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY"] = "1"

        ac["hy4_flash_ll_capacity"] = 384
    cc = dict(
        mode=3,
        backend="eager",
        cudagraph_mode="PIECEWISE" if p else "FULL_AND_PIECEWISE",
        custom_ops=["none"],
        cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32, 64]
        if p
        else [1, 2, 4, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 96, 192, 384],
        inductor_compile_config={"benchmark_combo_kernel": False},
    )

    def js(x):
        return json.dumps(x, separators=(",", ":"))

    cmd = [
        "vllm",
        "serve",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        "31556" if p else "31558",
        "--api-server-count",
        "1",
        "--hf-config-path",
        str(config_dir),
        "--tokenizer",
        str(model),
        "--served-model-name",
        "hy41-channel",
        "--dtype",
        "bfloat16",
        "--quantization",
        "compressed-tensors",
        "--tensor-parallel-size",
        "1",
        "--prefill-context-parallel-size",
        "8" if p else "1",
        "--data-parallel-size",
        "1" if p else "8",
        "--data-parallel-size-local",
        "1" if p else "8",
        "--enable-expert-parallel",
        "--all2all-backend",
        "deepep_high_throughput" if p else "deepep_low_latency",
        "--moe-backend",
        "deep_gemm_mega_moe" if p else "deep_gemm",
        "--max-num-seqs",
        "16" if p else "11",
        "--max-num-batched-tokens",
        "32768" if p else "384",
        "--max-num-scheduled-tokens",
        "32768" if p else "384",
        "--max-model-len",
        "262144" if profile == "256k" else "1048576",
        "--gpu-memory-utilization",
        "0.90",
        "--kv-cache-dtype",
        "fp8_ds_mla",
        "--attention-backend",
        "FLASHMLA_SPARSE",
        "--enable-prefix-caching",
        "--no-async-scheduling",
        "--language-model-only",
        "--limit-mm-per-prompt",
        '{"image":0,"video":0}',
        "--generation-config",
        "vllm",
        "--additional-config",
        js(ac),
        "--compilation-config",
        js(cc),
        "--kernel-config",
        js({"ir_op_priority": {"rms_norm": ["native"], "fused_add_rms_norm": ["native"]}}),
    ]
    if not p:
        cmd += [
            "--speculative-config",
            js(
                dict(
                    method="dfly",
                    num_speculative_tokens=5,
                    rejection_sample_method="synthetic",
                    synthetic_acceptance_length=4.4575 if profile == "256k" else 4.042,
                )
            ),
        ]
    if not p:
        env.update(
            VLLM_USE_AOT_COMPILE="0",
            HY41_LL_LIVE_ROWS="1",
            HY41_DP8_WARMUP_SYNC="1",
            HY41_CPU_EXPERT_MAP="1",
        )

    if not p:
        cmd[:1] = [sys.executable, str(HERE / "dserve.py")]
        cmd += ["--kv-cache-memory-bytes", str(74 * 1024**3)]
    return cmd, env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["p", "d"])
    parser.add_argument("profile", choices=["256k", "1m"])
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    p = args.role == "p"
    model = args.model.resolve(strict=True)
    hf = json.loads((model / "config.json").read_text())
    hf["text_config"].update(flash_deepep_ht=p, flash_deepep_native1536=not p)
    with tempfile.TemporaryDirectory(prefix="hy41-") as tmp:
        config_dir = Path(tmp)
        (config_dir / "config.json").write_text(json.dumps(hf))
        with shared_tables(model, config_dir) if p else nullcontext() as owner:
            cmd, env = make_command(model, config_dir, args.profile, owner)
            print(shlex.join(cmd), flush=True)
            subprocess.run(cmd, env={**os.environ, **env}, check=True)


if __name__ == "__main__":
    main()
