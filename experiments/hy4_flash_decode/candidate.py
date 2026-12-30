# SPDX-License-Identifier: Apache-2.0
"""HY4 Flash D-only trials on a fresh plugin copy. CLI validation by default."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def late_reduction(args, cfg, env):
    """Exercise the qualified plugin switch and a shared-stream-only control."""
    mode = getattr(args, "latent", "native")
    if mode == "native":
        return
    if (
        mode not in {"control", "late"}
        or (args.tp, args.dp) != (4, 1)
        or args.ep
        or args.offload
        or getattr(args, "adaptive", False)
    ):
        raise ValueError("Require resident non-EP TP4 with fixed DFly")
    src = args.src / "hcu_vllm_das/models/hy_v4_flash"
    for name, digest in (
        (
            "core_moe.py",
            "64a0e268b24942f3ae062cf3c2b21a45319c382922cc814da44a08ae307e615b",
        ),
        (
            "latent_reduction.py",
            "39014071bdeef3254daaf4d97b133e1ad185337674c7ebf786bbd3ed32756673",
        ),
    ):
        if hashlib.sha256((src / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Requalify {name} before latent TP experiments")
    env["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"
    cfg["hy4_flash_latent_reduce"] = mode == "late"


def make(args):
    tp, dp = args.tp, args.dp
    devices = list(map(int, args.devices.split(",")))
    if min(tp, dp, args.seqs) < 1 or min(devices) < 0 or not 0 < args.fraction < 1:
        raise ValueError(
            "Invalid device, parallel size, sequence limit or memory fraction"
        )
    if tp * dp != len(devices) or len(set(devices)) != len(devices):
        raise ValueError("Supply exactly TP x DP distinct devices")
    if args.private_engram and (not args.offload or dp < 2):
        raise ValueError("Private Engram requires host offload and multiple DP workers")
    if args.stripe_new and dp < 2:
        raise ValueError("Striping requires DP")
    if args.ep and dp < 2:
        raise ValueError("This EP trial requires DP")
    if args.drafts not in (2, 3, 5):
        raise ValueError("Supported draft counts are 2, 3 and 5")
    width = args.drafts + 1
    if args.port < 1024 or args.port > 65530 or args.seqs * width > args.budget:
        raise ValueError("Check ports and DFly token budget")
    if args.dp8_engram:
        if (
            not args.ep
            or (tp, dp) != (1, 8)
            or args.drafts != 5
            or args.offload
            or args.budget not in (64, 128)
        ):
            raise ValueError("Expected local EP8 DFly5 with sharded device tables")
    elif args.ep and args.budget not in (64, 384):
        raise ValueError("The native low latency transport requires 64 or 384")
    root = args.run.resolve()
    root.mkdir(parents=True, exist_ok=False)
    model = args.model.resolve(strict=True)
    src = args.src.resolve(strict=True)
    config = json.loads((model / "config.json").read_text())
    text = config["text_config"]
    if text["model_type"] != "hy_v4_flash":
        raise ValueError("Expected HY4 Flash")
    text.update(flash_deepep_native1536=args.ep, flash_deepep_ht=False)
    hf = root / "hf"
    hf.mkdir()
    (hf / "config.json").write_text(json.dumps(config))
    env = {
        "HCU_ADAPTER_HOST": "vllm",
        "VLLM_PLUGINS": "hcu_adapter",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "HIP_VISIBLE_DEVICES": args.devices,
        "VLLM_HOST_IP": "127.0.0.1",
        "VLLM_PORT": str(args.port + 3),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "PYTHONPATH": str(src),
        "TOKENIZERS_PARALLELISM": "false",
    }
    if getattr(args, "defer_autotune", False):
        # Torch 2.13 standalone_compile patches autotune_at_compile_time
        # to True, overriding the environment during code generation.
        env.update(
            VLLM_USE_STANDALONE_COMPILE="0",
            VLLM_USE_AOT_COMPILE="0",
            VLLM_USE_MEGA_AOT_ARTIFACT="0",
            # A common cache prefix can alias target and draft FX graphs.
            VLLM_DISABLE_COMPILE_CACHE="1",
        )
        env["TORCHINDUCTOR_AUTOTUNE_AT_COMPILE_TIME"] = "0"
    env["HY4_REPLAY_STRIPE_NEW"] = "1" if args.stripe_new else "0"
    for k in (
        "VLLM_CACHE_ROOT",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "XDG_CACHE_HOME",
        "TORCH_EXTENSIONS_DIR",
        "DG_JIT_CACHE_DIR",
        "CUDA_CACHE_PATH",
        "MIOPEN_CUSTOM_CACHE_DIR",
        "AMD_COMGR_CACHE_DIR",
    ):
        dest = root / "cc" / k
        dest.mkdir(parents=True)
        env[k] = str(dest)
    cfg = {"hyv4_flash_engram_cpu_offload": args.offload}
    late_reduction(args, cfg, env)
    if args.dp8_engram:
        cfg.update(hyv4_flash_engram_ep8=True, hy4_decode_ep8_trial=True)
        env.update(HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY="1")
    if dp == 1:
        cfg["hy4_flash_text_apc_trial"] = True
    if args.ep:
        cfg["hy4_flash_ll_capacity"] = args.budget
        # With nonzero RDMA storage, the single-node LL buffer must fit signed int32.
        env["VLLM_DEEPEP_BUFFER_SIZE_MB"] = "1024"
    if args.draft_sample not in ("greedy", "probabilistic"):
        raise ValueError("Invalid draft sampling method")
    spec = {
        "draft_sample_method": args.draft_sample,
        "method": "dfly",
        "num_speculative_tokens": args.drafts,
        "enforce_eager": False,
        "kv_cache_dtype": "fp8_ds_mla",
        "rejection_sample_method": "standard",
    }
    if getattr(args, "adaptive", False):
        spec["enable_adaptive_verification"] = True
    compilation = {
        "mode": 3,
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "cudagraph_capture_sizes": sorted(
            {1, 2, min(4, width)} | set(range(width, width * args.seqs + 1, width))
        ),
        "inductor_compile_config": {"benchmark_combo_kernel": False},
        "cache_dir": str(root / "cc" / "graphs"),
    }
    argv = [
        "vllm",
        "serve",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--api-server-count",
        "1",
        "--master-port",
        str(args.port + 1),
        "--data-parallel-rpc-port",
        str(args.port + 2),
        "--data-parallel-address",
        "127.0.0.1",
        "--hf-config-path",
        str(hf),
        "--tokenizer",
        str(args.tokenizer.resolve(strict=True)),
        "--served-model-name",
        "hy4-flash-int4-w4a8",
        "--trust-remote-code",
        "--tensor-parallel-size",
        str(tp),
        "--data-parallel-size",
        str(dp),
        "--data-parallel-size-local",
        str(dp),
        "--pipeline-parallel-size",
        "1",
        "--all2all-backend",
        "deepep_low_latency" if args.ep else "allgather_reducescatter",
        "--moe-backend",
        "deep_gemm" if args.ep else "aiter",
        "--max-num-seqs",
        str(args.seqs),
        "--max-num-batched-tokens",
        str(args.budget),
        "--max-num-scheduled-tokens",
        str(args.budget),
        "--max-model-len",
        "327680",
        "--gpu-memory-utilization",
        str(args.fraction),
        "--enable-prefix-caching",
        "--kv-cache-dtype",
        "fp8_ds_mla",
        "--attention-backend",
        "FLASHMLA_SPARSE",
        "--language-model-only",
        "--limit-mm-per-prompt",
        '{"image":0,"video":0}',
        "--generation-config",
        "vllm",
        "--reasoning-parser",
        "hy_v4",
        "--dtype",
        "bfloat16",
        "--quantization",
        "compressed-tensors",
        "--engram-config",
        json.dumps(
            {
                "cpu_offload": args.offload,
                "dp_shared_memory": args.offload and dp > 1 and not args.private_engram,
            }
        ),
        "--additional-config",
        json.dumps(cfg),
        "--speculative-config",
        json.dumps(spec),
        "--compilation-config",
        json.dumps(compilation),
        "--kernel-config",
        '{"ir_op_priority":{"rms_norm":["native"],"fused_add_rms_norm":["native"]}}',
    ]
    if args.dp8_engram:
        # The supernode plugin owns its EP tables and does not advertise
        # Core's Engram storage protocol. Offload was excluded above.
        pos = argv.index("--engram-config")
        del argv[pos : pos + 2]
    if args.ep:
        argv.append("--enable-expert-parallel")
    if args.profile:
        # Export before exec so the HIP runtime sees this at initialization.
        # The default can omit graph kernels from the DTK 26.10 profiler.
        env["HIP_GRAPH_ACCUMULATE_DISPATCH"] = "0"
        argv.extend(
            [
                "--profiler-config",
                json.dumps(
                    {
                        "profiler": "torch",
                        "torch_profiler_dir": str(root / "profiles"),
                        "torch_profiler_record_shapes": True,
                        "torch_profiler_with_stack": False,
                        "ignore_frontend": True,
                        "max_iterations": 6,
                    }
                ),
            ]
        )
    files = {
        str(f.relative_to(src)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(src.rglob("*.py"))
        if not f.is_symlink()
    }
    (root / "trial.json").write_text(
        json.dumps(
            {
                "argv": argv,
                "env": env,
                "files": files,
                "tp": tp,
                "dp": dp,
                "ep": tp * dp if args.ep else 1,
                "cards": len(devices),
            },
            indent=2,
        )
    )
    return argv, env


def check(argv):
    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs
    from vllm.entrypoints.cli.serve import cmd_init
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    # isort: split
    # Initialize the Core entry points before importing the extension.
    from hcu_vllm_das.models.hy_v4_flash import model

    if (
        not Path(model.__file__)
        .resolve()
        .is_relative_to(Path(os.environ["PYTHONPATH"]))
    ):
        raise RuntimeError(model.__file__)
    cli = FlexibleArgumentParser()
    subs = cli.add_subparsers(dest="subparser")
    for cmd in cmd_init():
        cmd.subparser_init(subs)
    parsed = cli.parse_args(argv[1:])
    parsed.model = parsed.model_tag or parsed.model
    cfg = EngineArgs.from_cli_args(parsed).create_engine_config()
    with set_current_vllm_config(cfg):
        model.validate_runtime(cfg)
        from hcu_vllm_das.models.hy_v4_flash.engram_ops import get_engram_cpu_offload

        get_engram_cpu_offload(
            cfg.engram_config, additional_config=cfg.additional_config
        )
        if (cfg.additional_config or {}).get("hy4_decode_ep8_trial"):
            from hcu_vllm_das.models.hy_v4_flash.engram_ep8 import ep8_options

            if ep8_options(cfg) != cfg.scheduler_config.max_num_batched_tokens:
                raise ValueError("Invalid EP8 decode exchange size")
    print(
        "VALIDATED",
        model.__file__,
        cfg.parallel_config.tensor_parallel_size,
        cfg.parallel_config.data_parallel_size,
        cfg.cache_config.enable_prefix_caching,
        cfg.speculative_config.rejection_sample_method,
        "adaptive",
        cfg.speculative_config.enable_adaptive_verification,
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["_check"]:
        check(sys.argv[2:])
        sys.exit()
    p = argparse.ArgumentParser()
    for name in ("run", "src", "model", "tokenizer"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("tp", "dp", "port"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument("--devices", required=True)
    p.add_argument("--stripe-new", action="store_true")
    p.add_argument("--dp8-engram", action="store_true")
    p.add_argument("--ep", action="store_true")
    p.add_argument("--offload", action="store_true")
    p.add_argument(
        "--private-engram",
        action="store_true",
        help="Use independently pinned host tables on each DP worker",
    )
    p.add_argument("--seqs", type=int, default=16)
    p.add_argument(
        "--draft-sample", choices=("greedy", "probabilistic"), default="greedy"
    )
    p.add_argument("--drafts", type=int, choices=(2, 3, 5), default=5)
    p.add_argument("--budget", type=int, default=384)
    p.add_argument("--fraction", type=float, default=0.90)
    p.add_argument(
        "--adaptive",
        action="store_true",
        help="Opt into Core adaptive DFly verification, retaining standard rejection",
    )
    p.add_argument(
        "--defer-autotune",
        action="store_true",
        help="Move Inductor tuning to first execution. Warm up before timing.",
    )
    p.add_argument("--latent", choices=("native", "control", "late"), default="native")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--start", action="store_true")
    args = p.parse_args()
    cmd, environment = make(args)
    os.environ.update(environment)
    if args.start:
        os.execv(
            sys.executable,
            [sys.executable, "-B", str(Path(__file__).with_name("serve.py")), *cmd[1:]],
        )
    os.execv(
        sys.executable,
        [sys.executable, "-B", str(Path(__file__).resolve()), "_check", *cmd],
    )
