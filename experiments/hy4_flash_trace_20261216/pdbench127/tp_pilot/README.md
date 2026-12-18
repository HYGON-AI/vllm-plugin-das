# HY4-Flash 单 P 的纯 TP2 对照

在 pod2c2 上比较 PCP16 EP16 MegaMoE 与独立 TP2 复制 8 份。约定物理卡共 16 张，服务端 vLLM 0.33，客户 CPU 客户端 0.24，Channel INT4 W4A8，KV fp8_ds_mla，APC 开启。P 独立输出一个 token。TP2 为 Eager 模式的 AITER MOE_C。单组 token 预算为 8,192，8 组预算总和为 65,536，空闲组的额度不能转借。TP2 不使用 EP、投机、跨实例 KV 或 PCP16 绑核。EXPERIMENTAL_PCP 变量只允许插件核对已审查的 Core033 补丁指纹。实际 PCP 大小为 1，additional_config 不请求 hy4_flash_pcp。

## 复现环境

原节点上保留试验目录和安装环境。下列命令依赖已有容器、试验依赖、同一模型和预先生成的 pdbench 目录。只有在 127 分配给本项目且原测试已结束时才能开启新的服务。禁止两个控制器共用一个试验目录。复查建议使用新的运行号，避免复用计时、缓存和日志。

```bash
N=/model_copy/chenhw5_hy4_night_20261216
C=chenhw5_hy4_flash_d_20261213
cd "$N/tpcheck18"
```

### 算子配置

版本对应的公共 CSV 在 /usr/local/lib/python3.12/site-packages/aiter/moe_c_configs 下。只读，原始指纹见 choice.json。该版本要求同时匹配 N、K。TP2 的 E=512、N=768、K=1536、topk=16、BF16、channel W4A8 在 gfx938 上未命中。probe_moe.py 使用原库中相同架构和 N 的已知两段模式作为候选，在实际 N、K 和 64 CU 上重新测量。判断依据为每个 M 的参考误差与设备耗时。每种配置每个 M 预热 5 次，再用设备事件计时 20 次取均值。生成输入和权重为固定种子的合成张量。每个 M 比对最多 8 行和独立 PyTorch 参考输出，同时检查所有行有限值。参考函数来自插件 tests/models/hy_v4/qualify_flash_w4a8_native.py，其中激活量化调用 AITER，SwiGLU 上限与模型一致，为 10。误差约束为仓库该检查的 NRMSE ≤ 0.03。没有全模型精度结论。

在新的独立试验目录中先放置该参考文件和本目录脚本。下列为历史运行命令，已有 m1、m2 和 atp2 时禁止覆盖，可直接核对并使用既有文件。

```bash
docker exec -w "$N/tpcheck18" -e HIP_VISIBLE_DEVICES=0 -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR="$N/tpcheck18/triton" "$C" python3 -Bu probe_moe.py "$N/tpcheck18/m1" 11201101+21201101
docker exec -w "$N/tpcheck18" -e HIP_VISIBLE_DEVICES=0 -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR="$N/tpcheck18/triton" "$C" python3 -Bu probe_moe.py "$N/tpcheck18/m2" 11204104+21004104
python3 -B build_tp.py atp2 m1 m2
```

build_tp.py 核对现有 attn_f610f2e2 的清单，复制到独立目录，加入每个进程单独加载的表。只在上述目标形状且精度和架构一致时替换查询目录，其余情况沿用 AITER 默认配置。使用原始分桶选最近 M。m1 / m2 的第一次微测不保证是最优调参。两种模式的复用以实际稳定性为准。

### 服务和诊断

```bash
trial=7
tag=tp2_q8192_v${trial}
python3 -B tp_trial.py 2 8192 "$trial"
systemd-run --unit=chenhw5-${tag}-1218 --property="WorkingDirectory=$N/tpcheck18" --property=StandardOutput=append:"$N/tpcheck18/$tag.log" --property=StandardError=inherit /usr/bin/python3 -Bu "$N/tpcheck18/tp_trial.py" 2 8192 "$trial" --start
```

只有一组 TP2 的预热诊断在第一步执行。两个桶固定输入及独立后缀池均已核对指纹。每个桶 C1 每轮 12 条，C2 每轮 24 条。原版 kit.bench 以不限速方式发给端口 31000，要求无新增 TTIR、无抢占、APC 在档、TTFT 相对波动小于 8% 才提前结束该档，最多三轮。检查每行结果，pilot_done 只表示预热程序已返回，不保证通过各项门槛。任何预热或两卡结果都不能作为 16 卡正式成绩。

### 整机验证

第一组 256K 低并发连续两轮稳定、其余卡空闲且仍有节点使用权时，才能在第二个会话扩展。第一组在显式切换前保持在线。expand 每波最多加载四组，可能与第一组两卡诊断重叠。整机测试在单组诊断全部结束后另行预热，其退出会停止其创建的附加组。独立服务的回环地址端口从 31000 到 31014，步长 2。转发端口 31300。每轮先到请求交给活跃请求最少的组，总转发数用于平局裁决。原始请求体和流式返回不改，失败不自动重试，指标保留每组原始计数器。pool_measure 使用客户原版请求脚本，另做预热，不改原协议的 10 条热身和 80 条正式请求，按 8、4、1 选择代表并发，每档重复两次。顺序与标准扫描不同，仅做同档对照。检查所有实例预热命中、编译和抢占。整机按 16 卡计，清单明确使用多实例并保守声明未清除所有编译缓存。对照仅供内部调优。

```bash
python3 -B expand.py "$tag"
python3 -Bu expand.py "$tag" --start
# 在第三个会话确认 expansion/status.json 为 ready 后运行
( source "$N/client_env.sh" && python3 -I "$N/tpcheck18/pool_measure.py" "$tag" 256k )
( source "$N/client_env.sh" && python3 -I "$N/tpcheck18/pool_measure.py" "$tag" 1m )
```

数据在 $N/$tag 下的 gpu*/、requests.jsonl、preheat_* 和 kit_*/out/p_only/。记录端口、每组卡号、argv、配置指纹及服务日志。C1 也按全部参与资源折算，不能按双卡分母汇报。实测跨后端变更包含 Graph、路由、NUMA 和 MoE 实现差异，不能归因为并行度一项。
