# HiSparse 固定 GPU KV 容量的长度验收

状态：**GPU 未实测（等卡）**。下文是后续持卡验收命令，不是测试结果。
当前对齐实现已写入 platform 注册、真实 manager/planner、executor factory、
InputBatch 发布、worker DMA 与 physical top-k 路径；KDA/indexer 混合组使用
上游联合峰值规划。组件状态与差异见 [HISPARSE_ALIGNMENT.md](HISPARSE_ALIGNMENT.md)。
自审另发现 C01（resident writer 未接线）和 H06（DMA 异常协议缺口），尚未修复。
当前 on 路径属于软件 BLOCKED；下列命令只作为修复后的验收计划。设备结论仍未验证，
不能把这些软件缺陷仅归为缺少 GPU 实测，不能记作容量成功。

## 固定控制项与 X / Y

在同一部署树、同一 commit、模型/tokenizer revision、dp2tp4（8 卡）和模型
特性开关下测试。GPU KV 固定 **每 rank 4 GiB = 4294967296 bytes**；8 rank 总和
32 GiB，不能把它当成单请求可用 32 GiB。host 每 rank 12 GiB，总计最多 96 GiB，
另计权重、workspace、host RSS 和 pinned 状态。

令 B 为 off/on 实际 page token 数的最小公倍数（packed 布局可能改变 block size）。
X 是 baseline 在该 GPU 预算下，通过 wheel 容量检查且
真实 prefill+decode 成功的最大 **B 对齐 max_model_len**；同时验证 X+B 容量失败。
若失败来自权重加载、算子、DP 启动或 tokenizer，不能据此确定 X。
Y 先取 X+B，再尝试 2X（不得超过模型合法最大长度与 host 全页容量）。
每个长度留出 32 个 output token，prompt 使用精确 token IDs，不能只调大
`max_model_len` 后发送短请求。CPU 小模型用例已覆盖 X=4、Y=6 的真实 wheel
allocator 行为；真实模型的 X/Y 数值仍**待测**，不得把示例值写成结果。

HiSparse 准入的两条容量条件是：host 能容纳 Y 的所有逻辑页；GPU 能容纳每步
真实 top-k union + 写尾页 + chunk 工作集。GPU 和 host 容量不相加。
完整 indexer、KDA 和 dense draft 的 GPU 足迹必须单独核算；规划器按各自 manager
策略和联合峰值核算，不能借 sparse 的 host 预算放宽这些 device 组。

## 持卡后启动命令

以下命令仅供未来 GPU 会话执行。本次不启动模型、不探测 GPU。
先设置绝对模型路径和工作集 W。真实 factory 已在插件实现：

```bash
cd /pod/vllm-plugin-das-2801-fork-31pro
export MODEL=/absolute/path/to/fixed-kimi-model
export RECLAIM_FACTORY=vllm_hcu.hisparse.executor:create_reclaim_runtime
export W=16384  # 示例；至少覆盖 max_decode_query_len*index_topk，还须核算 tail/chunk 的 device 峰值
export VLLM_PLUGINS=hcu,hcu_model,hcu_ops
export VLLM_HCU_HISPARSE_KV_CACHE_BYTES=4294967296
export VLLM_HCU_HISPARSE_HOST_OFFLOAD_GIB=0
export VLLM_HCU_HISPARSE_SKIP_MAXLEN_CHECK=0
unset VLLM_HCU_HISPARSE_GPU_BLOCKS
unset VLLM_HCU_HISPARSE_MAX_MODEL_LEN
export VLLM_LOGGING_LEVEL=DEBUG
mkdir -p artifacts/hisparse-capacity
git rev-parse HEAD > artifacts/hisparse-capacity/commit.txt
git diff > artifacts/hisparse-capacity/dirty.diff

# 仅定义命令；一次只运行一台 server，端口必须空闲。
capacity_server() {
  mode=$1
  length=$2
  export VLLM_HCU_HISPARSE_ALIGNMENT=$mode
  export VLLM_HCU_HISPARSE_RESIDENCY=0
  export VLLM_HCU_HISPARSE_GPU_BLOCK_RECLAIM=0
  export VLLM_HCU_HISPARSE_DEVICE=0
  export VLLM_HCU_HISPARSE_GATHER=0
  kv_args=()
  if [ "$mode" = 1 ]; then
  kv_config=$(python3 - <<'PY'
import json, os
print(json.dumps({
    'kv_connector': 'HiSparseConnector',
    'kv_connector_module_path': 'vllm_hcu.hisparse.connector_meta',
    'kv_role': 'kv_both',
    'kv_connector_extra_config': {
        'host_pool_gib': 12,
        'implementation': 'upstream',
        'device_buffer_size': int(os.environ['W']),
        'reclaim_runtime_factory': os.environ['RECLAIM_FACTORY'],
    },
}))
PY
  )
    kv_args=(--kv-transfer-config "$kv_config")
  fi
  vllm serve "$MODEL" --served-model-name capacity-model \
    --host 127.0.0.1 --port 8123 --trust-remote-code \
    --tensor-parallel-size 4 --data-parallel-size 2 \
    --kv-cache-memory-bytes 4294967296 --max-model-len "$length" \
    --max-num-seqs 1 --max-num-batched-tokens "$W" \
    --enable-chunked-prefill --scheduler-reserve-full-isl \
    --enforce-eager --no-async-scheduling --no-enable-prefix-caching \
    --seed 0 "${kv_args[@]}" \
    2>&1 | tee "artifacts/hisparse-capacity/mode${mode}-len${length}.log"
  return "${PIPESTATUS[0]}"
}
```

按实际部署补上相同的 DSpark/SP/DeepEP、量化和 attention 参数；off/on 必须一致。
不要使用 DecodeBench 或 native OffloadingConnector。模式 0 不启用 connector/alignment；
模式 1 才安装真实 factory。`RECLAIM_FACTORY` 是待实现/验证的服务集成项，仓库中的
`SynchronousReclaimRuntime` 只支持显式 CPU worker 协议，不能充当这个服务 factory。

在另一个终端准备精确长度的 prompt 并请求真实 prefill 与固定 32-token decode：

```bash
# L 与当前 capacity_server 的 length 相同。8 卡和 server 仅在未来 GPU 会话启用。
export L=131072  # 搜索候选值；不是已测得的 X
python3 - <<'PY'
import json, os, urllib.request
from transformers import AutoTokenizer
length = int(os.environ['L'])
tokenizer = AutoTokenizer.from_pretrained(os.environ['MODEL'], trust_remote_code=True)
base = tokenizer.encode('Remember the key 73519. Explain the mechanism. ', add_special_tokens=False)
prompt = (base * ((length - 32) // len(base) + 1))[:length - 32]
payload = dict(model='capacity-model', prompt=prompt, max_tokens=32,
               temperature=0, seed=0, ignore_eos=True, return_token_ids=True)
request = urllib.request.Request('http://127.0.0.1:8123/v1/completions',
    data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
with urllib.request.urlopen(request, timeout=3600) as response:
    result = json.load(response)
assert result['usage']['prompt_tokens'] == length - 32, result
assert result['usage']['completion_tokens'] == 32, result
assert len(result['choices'][0]['token_ids']) == 32, result
with open(f'artifacts/hisparse-capacity/response-{length}.json', 'x') as f:
    json.dump(result, f, indent=2)
PY
```

从可容纳的 B 对齐长度开始，执行 `capacity_server 0 "$L"` 并请求，结束该 server
后翻倍搜索失败点，再按 B 粒度二分，记录 X 和 X+B。设置 `X`、`B` 为实测值后：

```bash
# 分别执行，每次先停止上一台本次测试启动的 server。
capacity_server 0 "$X"
capacity_server 0 "$((X + B))"  # 必须是 GPU KV 容量失败
export Y=$((X + B))
capacity_server 1 "$Y"
```

对 Y 的响应文件使用独立的 on 结果目录。另以足够大的 GPU KV（例如每 rank 12 GiB，
若仍不足则增加）跑同一个 Y prompt 的 residency-off greedy reference，逐 token
比较候选输出；4-GiB baseline 在 Y 失败时不能提供正确性参考。
DP=2 必须分别记录两个 replica，并通过 executor/rank 追踪证明两组 TP4 都收到
长请求；只请求到其中一个 replica 不能宣称 dp2 验证完成。

## 判据与证据

- 记录实际 X、X+B 的失败日志、Y>X 的成功响应及 prompt hash/token 数。
  baseline 与 on 实际预分配的 GPU KV 均为 4 GiB/rank，误差至多一个分配页；
  不能通过 block override、增大 slab、跳过 max-length 检查或缩短 prompt 成功。
- Y 真正发生 D2H spill 和 HOST hit 的 H2D restore，所有 TP rank ACK 后才归还
  BlockPool。记录 `gpu_blocks_returned/gpu_blocks_restored/gpu_free_blocks`、
  `GPU_to_CPU_bytes/CPU_to_GPU_bytes`、req_to_blocks、host slot 与 table version。
- 人为压力使旧 GPU 块被另一所有者写入，再命中旧页；恢复 byte-equal，greedy token
  IDs 与 reference 全相同。不能只分配 host 内存或走 host shadow gather 当作卸载。
- 固定 W 下 resident 高水位平台化、host-only 页随 Y 增长；无 NULL/stale 选中页进入
  kernel，无双 free/负 refcnt，完成后 lease、pending transfer、host 预留归零。
- 预分配 KV slab 的 reserved bytes 不会因 free_blocks 降低；验收比较相同小 slab
  内的可复用块与可服务长度。记录权重/workspace/scratch 和 host RSS，分别核算。
- 任一 factory、混合 group、prefill、late-top-k、InputBatch publisher 或 TP/DP
  屏障仍未支持则记 BLOCKED，并保留 traceback；CPU 测试通过不能替代 GPU 结果。

归档 commit、dirty.diff、模型 revision、8 rank 的 KV/host 参数、命令、日志、
响应、字节校验和计数快照。当前结果栏：X=待测，Y=待测，**GPU 未实测（等卡）**。
