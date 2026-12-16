# HY4-Flash 0.33 单 P 和单 D 调优记录

## 复现条件

使用 HY4-Flash Channel INT4 W4A8，两个独立角色各 16 卡，gfx938、64 CU、PyTorch 2.13.0、DTK 2610。部署的是 vLLM 0.33 本地适配环境，FlashMLA 构建号 g07ceff，DeepGEMM 构建号 g1b0abc。此目录的测试依赖同版 Core、Adapter 和插件，不能仅凭插件提交复建所有二进制包。

- P 采用 TP1、PCP16、EP16、MegaMoE，调度 token 预算 40960，单请求生成首 token。
- D 采用 TP1、DP16、EP16，每路 11 序列、72 token 预算，DeepEP LL 容量 128，GEMM hint 64。DFly5 使用 synthetic_acceptance_length 4.5，模拟接受率 70%。预置 176 条真实上下文到各 DP rank，校验重复访问只计算最后一个输入 token 后开始计时。
- 两端使用分片 Engram 和 fp8_ds_mla，最大长度 327680。温度 0.9，流式，不限发压速率，不经代理。每组预热 146 次，正式测量 1200 次。检查另一端请求计数增量为零，剔除准备和 profiler 时间，计入正式请求收尾。
- 256K 桶每请求输入 105985，共享 101376，D 输出 832。1M 桶输入 309249，共享 292864，D 输出 532。取分桶均值范围内的固定长度，不覆盖真实长尾和满长 1M。P 每卡总输入、未命中输入和 D 每卡输出分别按对应 token 数乘 60，除以总秒数和 16。
- 每次只选用 enabled.json 内对应版本和角色的一整组增量开关。开关均默认关闭。复现旧路径时，清除其他新增开关再重启对应服务。保留旧的基础启动参数。

## 各项改动

| 提交 | 说明 | 检查 |
| --- | --- | --- |
| 367554d | 保存本次 trace 前已完成的部署适配 | 两节点 107 个最终工作文件哈希一致，基线排除本轮的增量 |
| 66df4d6 | 纯文本 MRoPE 使用连续 int32 暂存 | check_text_mrope.py 用模拟 UVA 检查位置及回退 |
| 7cca06c | D16 跳过专家输出的冗余清零 | 有效行、未写行填充 NaN、最终合并 |
| c96fb96 | 融合 DP 掩码 | 第一轮服务未启用，第二轮启用 |
| 9433e2e | FP8 全局注意力保留 32 头，D 的 SWA 读取 512 列 | check_leaf.py 对照输出、LSE 和图回放 |
| 62d394c | D16 DFly5 融合滑窗索引生成 | check_fill.py 校验空段、补齐和窗口边界 |
| 193f087 | 将有效专家行分配给本卡所有工作组，省去临时激活写回 | 仅限 32 专家、每专家容量 2048。qualify_flat.py 检查 D16 的量化、GEMM2 和组合结果 |
| fd3a3a0 | iHC pre 的 K 分块与 warp 数分档 | 2048 行及以上选择 4096/4，其余选择 2048/4。两阶段保持 FP32，归约次序有变化 |

## 局部验证

在与服务相同的环境和可用设备上运行。设置 HY4_FLASH_MODEL_PATH 指向已有权重目录。离线的模拟分布不表示客户的真实路由。

```bash
export HCU_ADAPTER_HOST=vllm
export VLLM_PLUGINS=hcu_adapter
python3 check_text_mrope.py
python3 bench_ihc.py 24 60 66 2320 2565 8192
python3 check_ihc.py
python3 check_leaf.py --sizes 24 60 66 72 2072 2491 --page-step 2 --repeat 13
python3 check_fill.py --sizes 6 24 60 66 72 --repeat 33
python3 bench_fused_dp_mask.py
python3 bench_flat_workers.py
FP8_CASES=swa FP8_CONFIGS='split1 split2 generic gpf hs8' bash scan_fp8.sh --sizes 24 60 2320 2565 --page-step 2 --repeat 15
```

最后一条命令测试库内调度选项。该版本下 K512 的 gpf、hs8 被拒绝，强制 split2 变慢，保留默认值。独占 16 卡时另运行以下命令。

```bash
torchrun --standalone --nproc-per-node=16 qualify_flat.py
```

iHC 检查使用实际权重与合成 BF16 输入，关注最大相对 L2 误差和门控差异。其余逐位验证仅涉及对应算子和测试覆盖的形状。所有结果只用于性能评估，未验证端到端模型精度。
