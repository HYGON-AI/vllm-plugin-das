# HY4 Flash PCP4 EP4 的 P 端插件基线

这里重建的是 `fused_gate_rank1_mqa_20261227/src` 中的 `hcu_vllm_das` 基线。后续的 SWA、投影、Top512、RPC 和其他调优需在这个独立目录上继续应用相应变更。单独构建此目录不会启动服务，也不会重现最终性能数据。

## 重建源码与 CPU 扩展

执行目录为本 README 所在目录。请在新目录构建，服务容器采用 CPython 3.12，使用相应开发头和 C 编译器。若独立导出而没有 Git 元数据，请显式指定 REPO。

```bash
repo=$(git rev-parse --show-toplevel)
dst=$(mktemp -d)/src
make build PYTHON=python3 REPO="$repo" OUT="$dst"
make verify PYTHON=python3 REPO="$repo" OUT="$dst"
```

仅需检查 Python、C++ 和 HIP 源文件时，可在另一个新目录运行。

```bash
audit=$(mktemp -d)/src
make source-only PYTHON=python3 REPO="$repo" OUT="$audit"
make verify-source PYTHON=python3 REPO="$repo" OUT="$audit"
```

`source.json` 中的 SHA256 来自实测环境源码。参考工作树为 `a811e87a4f49991cd32833e6d02d39280cbdb3a5` 对应的 `adapter_extension/src`。只要工作树所需文件内容一致，可以从另一提交重建。基线包含 401 个包内源文件。其中 382 个逐字节复用现有仓库，15 个文件内容有差异，4 个文件为新增。差异和新增文件来自 `overlay/`。参考工作树另有 5 个试验模块未在基线出现，它们保留在仓库中，生成的副本仅包含清单列明的文件。其他模型的 `triton_tmp_dir`、原编译缓存及预编译二进制均未纳入此重建范围。

生成目录采用独立临时树，所有输入和输出需匹配 SHA256。默认构建使用仓库内 `experiments/hy4_flash_trace_20261216/pdbench127/token_ids/{build.py,_hy4_ids.c}`，现场编译 `_hy4_ids`。哈希校验之外还会检查 int32 正常、溢出、异常类型的处理。Python 小版本或编译器改变时，二进制哈希可能不同。请在下一阶段加入插件改动前完成这里的校验。

## 运行环境核对

```bash
make check-env PYTHON=python3
python3 -B check_env.py --packed-rpc-src "$PACKED_RPC_SRC"
```

第一条在复测容器离线核对 Python、Python 包版本、关键库及框架源码，不接触设备。第二条用于已经应用后续更改的 `packedrpc/src`，需要加载对应服务的环境变量，并把 `PACKED_RPC_SRC` 设为后续构建产物的真实路径。脚本核对既有记录，不会尝试下载、加载或执行 GPU 算子。缺失或版本不同将返回错误。核对通过仅表示对应文件和记录匹配，不证明选路、精度或吞吐。

- 已按每个包的 RECORD 逐项检查实际安装文件。DeepGEMM、FlashMLA 与 LightOp（含 lightop.libs）分别检验 906、6、1089 项，均与安装包一致。核对脚本保存关键文件摘要，外部安装包另行取得。
- vLLM 0.33 的 5 个 Python 文件有更改，目标内容对应仓库的 `experiments/hy4_flash_pcp_20261209/core033_pcp_global_write.patch`。HCU Adapter 有 4 处更改，其中 3 处已核对仓库的 `experiments/hy4_flash_share_20261212/adapter_runtime_metadata.patch`。第四项是本项目的 `adapter_flashmla_optional_abi.patch`，只修改 `hcu_adapter/bridges/vllm_sparse_flashmla.py` 的接口检查。
- 复测环境的 RPC 组四个 worker 均加载过独立 MQA rank、MLS、DSA H32、SWA512 和 Top512 库。四卡 RPC 选项的库和 BMM 表的摘要见 `check_env.py`，不适用于所有基线和其他变体。此目录不提供这些库。需要使用已获授权的相应版本，MQA rank 还需对应的算子校验记录。
- MQA rank 的使用条件包括 `gfx938`、64 CU、指定版本的 DeepGEMM、H16 与 page64 布局。启用时由 `HCU_HY4_FLASH_MQA_RANK_ROOT` 指向包含 `encoded/kernel.so`、`gpu_exit.json`、`gpu_result.json` 的目录。其余专用库和 BMM 表路径分别来自 `HCU_HY4_FLASH_MLS_SPECIALIZATION_LIB`、`HCU_HY4_FLASH_DSA_RESIDENT32_LIBRARY`、`HCU_HY4_FLASH_SWA_RESIDENT512_LIBRARY` 和 `ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH`。后续 Top512 目标文件位于对应 RPC 产物的 `hcu_vllm_das/models/hy_v4_flash/libhy4_top512_qualified.so`。


## FlashMLA 接口适配

当前服务指定 `--attention-backend FLASHMLA_SPARSE` 和 `--kv-cache-dtype fp8_ds_mla`。HCU Adapter 在平台注册时检查 `flash_mla_sparse_fwd` 的参数。FlashMLA `g52f346` 在原有七个参数后追加了可选参数 `v` 和带默认值的关键字参数。原检查要求参数名列表完全相等，会拒绝这一接口。项目补丁要求前七个参数的名称、位置传参能力及原有默认值仍兼容，追加参数必须有默认值。补丁不改变算子、算法、KV 格式和服务调用时的七个参数。

可先在一次性复测容器里检查发行包的原始文件，确认是否需要应用。只在当前解释器所属的独立环境中执行，宿主机或共用环境保持不变。

```bash
site=$(python3 -c 'from importlib.metadata import distribution; print(distribution("hcu_adapter").locate_file(""))')
bridge=hcu_adapter/bridges/vllm_sparse_flashmla.py
before=edb1662f3bfb96dfc56337aa450f88daa287948c549760fbcd48563796c65190
after=f945b21d7a004173d4839680c4b4fc37105d515ec17f721027c7ccc042e889a6
actual=$(sha256sum "$site/$bridge" | cut -d' ' -f1)
if [ "$actual" = "$before" ]; then
    patch -d "$site" --batch --forward --fuzz=0 -p1 < adapter_flashmla_optional_abi.patch
fi
test "$(sha256sum "$site/$bridge" | cut -d' ' -f1)" = "$after"
```

以上末行应返回 0。补丁前文件为发行包 RECORD 登记的 6,699 字节，补丁后为实际运行的 7,214 字节。其他版本请重新检查接口。该补丁仅解决一处 ABI 差异，其余运行环境仍需按上文核对。

## 动态 IndexPool

RPC 运行环境另有一个临时 HCU Adapter 目录，优先级高于已安装的 `hcu_adapter`。复用仓库中的生成器即可，不需要复制第三方源码。请在**目标容器内**生成，生成的软链接依赖容器内安装路径。下面的 `repo` 和 `PACKED_RPC_SRC` 分别指仓库根目录、已完成后续变更的服务源码路径。

```bash
indexpool=$(mktemp -d)/indexpool
python3 -B - "$repo" "$indexpool" <<'PY'
import hashlib
from importlib import metadata
from pathlib import Path
import runpy, sys

repo, out = map(Path, sys.argv[1:])
installed = Path(metadata.distribution("hcu_adapter").locate_file("hcu_adapter")).resolve()
generator = repo / "experiments/hy4_flash_share_20261212/prepare_dynamic_indexpool.py"
runpy.run_path(str(generator))["build_overlay"](installed, out)
expected = {
    "_paged_mqa_mask_triton.py": "26af9bbaf9d847f47f550ea985fc2f3964c43b378d51455890d93969b944a01d",
    "indexer_topk_lightop.py": "7d1e95754f6a97cc2a389db32f516224dc43e035e35d5b9d4472c9ab66344761",
}
for name, checksum in expected.items():
    file = out / "hcu_adapter/kernels" / name
    if hashlib.sha256(file.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"IndexPool kernel mismatch: {name}")
for file in out.rglob("*"):
    if file.is_symlink() and not file.exists():
        raise ValueError(f"Broken overlay link: {file}")
PY
export PYTHONPATH="$indexpool:$PACKED_RPC_SRC${PYTHONPATH:+:$PYTHONPATH}"
```

实测环境内两份动态 kernel 与上述生成器输出逐字节一致。其余 131 条软链接均指向有效的已安装文件或目录。应在服务退出后再清理这个临时目录。
