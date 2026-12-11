# Qwen GDN CK prefill（vLLM 0.33，gfx936）

选用 CK 时，Qwen 层在构造 dense initial_state **之前**分流。CK 运行 cumsum → KKT+solve → recompute W/U → indexed scan → output。scan 根据 GPU 上每请求的 history flag 从独占工作槽恢复，或从零起算；在严格内部的 64-token 边界直接写 FP32 快照，并在结束时原地更新工作槽。工作槽和 checkpoint 都使用实际 recurrent cache 的 64 位行 stride，无需回写 dense final_state。卷积、卷积历史快照、RMSNorm、decode/MTP 不变。

## 构建、启用、回退

在每个 worker 所用的 DTK 容器/用户下，从插件仓库根目录执行一次（不在请求或 Graph 捕获时编译）：

```bash
bash adapter_extension/src/hcu_vllm_das/csrc/gdn_ck/build.sh
export VLLM_HCU_MAMBA_PREFILL_CHECKPOINT=1  # 需要 align 内部快照时启用
export VLLM_HCU_GDN_CHECKPOINT_BACKEND=auto
# vllm serve 参数：--gdn-prefill-backend hcu-ck --enable-prefix-caching --mamba-ssm-cache-dtype float32
```

开关就是 `--gdn-prefill-backend`：`hcu-ck` 在 `hcu-aiter` 之外额外接管合格的 packed prefill，不满足 CK 条件时回退到 `hcu-aiter` 的 HIP 核；`hcu-aiter` 或 `triton` 不安装、也不走 CK。`VLLM_HCU_GDN_PREFILL_BACKEND=hcu-ck` 可替代 CLI，`VLLM_HCU_GDN_CK_PREFILL=0` 是否决开关，优先级高于后端值。

默认产物为 `~/.local/lib/vllm-hcu/libgdn_ck_v1.so`。也可给构建脚本传绝对输出路径，并设置 `VLLM_HCU_GDN_CK_LIBRARY` 指向它。源代码来自插件包及当前容器的 AITER CK 头文件；不修改 wheel，不使用实验目录或 /tmp 中的旧 .so。worker 首次实际命中时记录 `GDN prefill dispatched to CK gfx936`，含是否同时导出 checkpoint。服务已运行时需要重启 worker 才读取开关；取消 CK 开关即可回到原实现。

仅接管已审计的 Qwen GDN Triton 前端 + hcu-aiter 路线、TP1、本地 HK16/HV32 和 K=V=128、BF16 Q/K/V、FP32 gate/beta 和 VK 状态池，packed 总 token 数 257–10240（不限制单条请求的总长度）。手工指定 checkpoint 后端时遵从该选择。形状、平台、dtype、FlashInfer 计划、CK 库或 Core 版本不满足条件时，保留原 gather/递推/提交及 checkpoint provider；CK 已发射后遇错直接报错，不重复修改状态。依赖 vLLM scheduler 对工作槽和 checkpoint 目标的独占写契约；物理 0 是 NULL，不能用作工作或快照槽。

## 验证

```bash
HIP_VISIBLE_DEVICES=5 VLLM033_HCU_TEST=1 VLLM033_CK_LARGE_TEST=1 python3 -m pytest -q \
  tests/vllm033/test_gdn_ck_prefill.py tests/vllm033/test_gdn_aiter.py tests/vllm033/test_mamba_prefill_checkpoint.py
```

大地址测试需空闲显存 >10 GiB，使用同一物理池并动态切换工作槽和 checkpoint 目标做 HIP Graph replay。层级测试使用真实 Qwen Core、post-conv 和 checkpoint provider（卷积用 identity 隔离），检查冷/热混批、FP32 状态、卷积快照、无 checkpoint 及原后端回退，不是端到端性能测试。
