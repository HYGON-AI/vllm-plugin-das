# Adapter 启动阶段默认卡初始化候选补丁

2026-12-14 更新：两节点已按用户要求再次释放，模型容器保持停止，自动续测关闭。
最新三文件修复已写入我们自己的停机容器，尚无修复后的正式性能结果。
本目录中的准备和检查脚本不会启动模型服务。

单 P16/D16 的正式测量为 RPS 0.858、平均 TTFT 21.153 秒、平均 TPOT
141.963 毫秒，未达标。单 D 短输入测量仍有 136.309 毫秒 TPOT；改为
eager DFly 草稿后为 134.428 毫秒，仅改善约 1.4%。此前 profile 观察到
rank0 部分计算 kernel 明显慢于其余 15 个 rank，需进一步定位。

已定位的启动行为是 `hcu_adapter.bridges.vllm.detect_hcu()` 默认路径调用
`torch.cuda.get_device_properties(0)`。真实 Torch 2.13 的离线保护检查证实，
该调用在尚未初始化时进入 `_lazy_init()`。平台识别早于 worker 的设备绑定，
因而可能在多个进程中提前建立默认卡上下文。

候选补丁改用当前 Adapter 已有的 `infra.hip_metadata.architecture(0)`。
该接口按可见 HIP ordinal 的 PCI 地址查询架构，避免通过 Torch 查询属性；
显式传入 `torch_module` 的原有接口保持原样。没有修改模型计算或采样逻辑。
夏博原容器的同一文件与本次基线 SHA256 一致，因此此线索尚不能解释全部性能差距。

准备时锁定原始文件 SHA256：
`12076ec7129e2e47b52686244c41340f01275eee339ea06a09dc0a0f86cd4810`。
脚本只能写到独立候选文件，不会覆盖输入文件或安装目录。

```bash
python3 prepare_adapter_no_context.py \
  --source /path/to/archived/hcu_adapter/bridges/vllm.py \
  --output /path/to/candidate/hcu_adapter/bridges/vllm.py \
  --patch /path/to/adapter_no_early_context.patch
python3 verify_adapter_no_context_cpu.py \
  --source /path/to/archived/hcu_adapter/bridges/vllm.py \
  --result /path/to/cpu_validation.json
```

10 项 CPU 检查通过，包括默认路径、显式依赖注入、无设备、非 HIP、非海光、
不支持的架构、元数据查询失败以及基线版本漂移。另在没有 `/dev/kfd`、
没有 `/dev/dri` 的 CPU 容器中，用真实 Torch/Adapter 检查了默认探测及平台选择。
这项检查注入了 HIP 元数据返回值，不能替代真实硬件上的元数据兼容性验证。

恢复节点使用权限后，先验证真实 HIP 元数据与 Torch 架构查询一致、检查各进程
默认卡上下文和设备绑定，再做相同配置的单 D A/B。有效后才重新预热并测完整 PD。
128K 新缓存盐下的输出一致性检查也仍待排查；当前结果不能作为最终精度或优化性能结论。

## 完整启动链排查后的版本

最初只修改 `detect_hcu()` 还不足以消除额外上下文。实际完整启动检查继续发现
LightOp、AITER 和 Boltops 在导入时查询设备属性。已有的
`infra.lightop_metadata` 兼容机制未接入当前 vLLM 启动入口。

最新 [准备脚本](prepare_adapter_runtime_metadata.py) 与
[三文件补丁](adapter_runtime_metadata.patch) 同时处理：

- 平台发现使用已有 HIP 元数据接口；vLLM 在导入厂商模块前安装元数据兼容机制。
- 为已观察到的 AITER/Boltops 模块补充精确的导入目标，以及设备名称查询。
- Torch 尚未初始化时使用兼容查询；初始化后恢复 Torch 原生的当前设备和名称查询，
  避免把 ctypes 操作带入编译路径。

脚本校验原始三个文件的 SHA256，只写独立输出目录。调用参数为
`--source-root`、`--output-root`、`--manifest` 和可选的 `--patch`；准备脚本本身不安装包。
运行环境来源为本次已归档的 Adapter `0.5.22+dtk2610.torch2130.2611291110.gd2eaeb`。
不能强行应用到夏博新 wheel 等不同源码版本。

V3 完整启动链已在两侧真实环境通过 P/D CLI 与 EngineConfig 检查，拦截到的
提前 Torch 初始化次数均为 0。重新加载时，P/D 各自只观察到 16 个分配显存的
worker，每个 worker 只分配自己的卡；此前在 0 号卡额外分配显存的 API/EngineCore
和其他 worker 消失。用户随后要求释放节点，因此没有进入单 D 或完整 PD 测量。

V4 在上述基础上补充初始化后的 Torch 原生查询路径。
[CPU 编译检查](verify_metadata_compile_cpu.py) 在无 GPU 设备节点的容器中通过四项检查：
初始化前不调用 Torch 设备 API、初始化后不走 ctypes、复现旧查询在 FullGraph 下的
ctypes 错误、新查询通过 CPU Tensor 的 FullGraph 检查。测试注入了设备返回值，
不能替代实际 D 模型的 GPU Graph 验证。

当前两个停机容器保存 V4；已通过真实启动检查的是 V3。
下一次获准使用节点后仍需完成 V4 的加载、Graph、数值一致性及性能验证。
