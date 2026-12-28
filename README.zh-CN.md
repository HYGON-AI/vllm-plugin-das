# vLLM HCU Plugin — v0.36.0

[English](README.md) | [简体中文](README.zh-CN.md)

主线 `main` 面向官方 vLLM 0.36.0，通过 `adapter-das` 提供海光 HCU 优化。
构建入口为独立项目 [`adapter_extension/`](adapter_extension/)，分发名为
`hcu-vllm-das-plugin`，Python 包名为 `hcu_vllm_das`。

## 版本兼容与三仓职责

目标为 epoch 为零的 vLLM 0.36 发布线，接受 patch、RC、dev、post 和 local
后缀。包版本与官方提交见
[version.py](adapter_extension/src/hcu_vllm_das/version.py)。版本准入通过
不等于 native ABI、算子或模型验收通过。

- vLLM 负责官方模型、调度、分配与执行接口。
- Adapter（宿主分发名 `hcu-adapter`、内核分发名 `sgl-kernel`，
  包名 `hcu_adapter`）负责真实 HCU 身份、
  runtime 准入、平台/通用插件入口和进程健康。
- 本 Plugin 经 `hcu_adapter.extensions` 接入可选 RMSNorm、FlashAttention、
  SlimQuant 与 AITER INT8 专家 provider。AITER INT8 使用 Core 公开后端注册接口；
  量化选择、权重加载、模型路由与 MoE runner/归约仍归 Core 所有。
  各 provider 独立检查前置条件与验收门槛；历史私有覆盖路径保持退休。

Plugin 分发版本统一为 `0.36.0`，与 vLLM 发布线对应。仓库根目录的
`vllm_hcu` 源码保留为 vLLM 0.28.1 历史开发参考；根目录 `setup.py`
会在导入 Torch 前拒绝构建并提示使用 `./adapter_extension`，避免本分支
误产出旧 wheel。历史构建应使用对应的原发布分支。

## 构建与安装

在隔离环境中准备 ABI 匹配的 DTK PyTorch、Triton 和所需 vendor 库。
按下文说明把三个前置包放在 `/wheels`，然后从仓库根目录执行。

```bash
python3 -m pip wheel --no-deps --no-build-isolation \
  --wheel-dir ./dist ./adapter_extension
python3 -m pip install --no-deps --no-index --find-links /wheels 'vllm==0.36.0'
python3 -m pip install --no-deps /wheels/sgl_kernel-*.whl /wheels/hcu_adapter-*.whl
python3 -m pip install --no-deps ./dist/hcu_vllm_das_plugin-0.36.0-*.whl
vllm --version
```

请使用 [Adapter 主线](https://github.com/HYGON-AI/adapter-das/tree/main) 同一批次构建的
`sgl-kernel` 和 `hcu-adapter`。将两个包和与 DTK 匹配的 vLLM wheel 放在
`/wheels`，每个包保留一份。上面的安装命令允许 vLLM 带本地构建后缀。

## 启动与验证

将示例路径替换为本地模型。先启动 Python 服务，停止后再用包含 Rust 前端的
vLLM wheel 执行第二条。两个前端都通过官方入口自动发现 Adapter 和 Plugin。

```bash
vllm serve /models/Qwen3-8B
```

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve /models/Qwen3-8B
```

从仓库根目录运行源码检查。再按 [测试映射](.github/configs/hcu-test-map-v036.json)
选择 [设备与多卡测试](tests/vllm036/)。安装态、模型精度和图调度单独验收。

```bash
python3 tools/run_v036_ci.py --tier source --junit source.xml
```

参阅 [Plugin 指南](adapter_extension/README.md)、
[上游优先升级说明](skills/upgrading-vllm-hcu-upstream-first/SKILL.md) 和
[代码审查清单](skills/vllm-hcu-mr-review/SKILL.md)。历史发布线的验证结果仅供参考。

## 许可证

Apache License 2.0，见 [LICENSE](LICENSE)、[NOTICE](NOTICE) 和
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
