# HY4-Flash W4A8 单 D 缓存复用诊断

2026-12-16，vLLM 0.33，DP16、EP16、DFly5，KV block 为 256 tokens。测试与服务配置来自 opt03tail。所有流量都在自己的服务上，未修改客户代码、模型和现有路由。

## 已验证

客户仓库 compute-dev/ai_infra_perf_prepare 提交 337739c 内的 probe_server 对两个服务各发送一次流式请求，两个端点都返回 8 个 token 和完整 usage。这个检查只确认短请求接口可用。probe_actual.jsonl 记录可读取的指标。

单 D 空载、并发 1。每个对照组内反复发同一条提示，组间使用不同的随机前缀，输出 1。默认负载均衡先轮流选了 16 个副本，前 16 次没有缓存命中。第 17、18 次回到原副本，各命中 512/552。另一组第一次由原生策略选副本，其余五次用服务支持的 rank 请求头重访该副本，每次都命中 512/551。原始计数见 dp_cache_probe.jsonl 和 dp_cache_sticky.jsonl。后者仅用于定位问题，客户原版客户端不传此头。

```bash
python3 -B probe_endpoints.py --kit "$KIT" --p "$P_URL" --d "$D_URL" --model "$MODEL"
python3 -B dp_cache_probe.py "$D_URL" "$MODEL" 18
python3 -B dp_cache_probe.py "$D_URL" "$MODEL" 6 --stick-to-first
```

## 待验证的服务端方案

local_route.py 提供一个单 API 进程、固定 16 个副本的离线候选。首次按原负载均衡选副本，用 token 序列和 cache_salt 的摘要记住位置。相同提示优先回到上次副本。有排队、缓存压力过大或达到请求上限时回到原路由。显式指定的 rank、流式输入会话、嵌入、多模态、LoRA 和池化走原逻辑。该提示只选择副本，命中仍由引擎核实。未在运行服务内挂钩，缓存被淘汰、进程重启和并发拥塞时无法保证命中。

```bash
python3 -B check_route.py "$CORE_ROOT/v1/engine/core_client.py"
```

测试只提取已核对哈希的 vLLM 0.33 选路方法，给定合成的空闲负载快照，顺序访问 200 条独立请求再等序回放。首次每个副本分到 12 或 13 条，回放时默认同副本次数为 0，候选为 200。这个计数只表示两遍选择位置相同。它无法推算真实命中率、TPOT 或吞吐。正式评估时还要实测客户规定的灌入、逐档重访和回放，检查每轮缓存命中率是否达到 99.9%。

profile_lengths.py 仅用客户生成器的固定前缀和第 1、2、40 个后缀，通过在用模板的本地 /tokenize 入口核对 token 数。256K 的三个样本为 103521，1M 为 306493，均与直接发送目标整数长度的 token ID 不同。按 256 个 token 一块，若只重算末块，回放预期至少要重算 97 和 61 个 token。精确命中率仍要从实测计数器读取。脚本需要与原项目一致的模型目录和服务端口，命令为 python3 -B profile_lengths.py "$KIT" "$MODEL_DIR"。
