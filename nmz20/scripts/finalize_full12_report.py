import datetime as dt,json,subprocess
from pathlib import Path
WORK=Path('/pod/workspace/wt_hisparse_nmz20')
folder=Path(json.loads((WORK/'nmz20/full12-latest.json').read_text())['folder'])
c=json.loads((folder/'config.json').read_text())
rows=[]
for b in c['benchmarks']:
 m=b['metrics'];rows.append(f'| {b["label"]} | {b["actual_input_tokens"]} / 1024 | {m["completed"]} / {m["failed"]} | {m["mean_ttft_ms"]/1000:.3f} | {m["mean_tpot_ms"]:.3f} | {m["output_throughput"]:.3f} | {m["total_token_throughput"]:.3f} | {m["duration"]:.3f} |')
table='| 档位 | 实际输入 / 输出 tokens | 成功 / 失败 | TTFT(s) | TPOT(ms/token) | 输出 tok/s | 总 tok/s | 请求耗时(s) |\n|---|---|---|---|---|---|---|---|\n'+'\n'.join(rows)
raw='\n'.join(f'- [{b["label"]} benchmark JSON]({b["result"]})' for b in c['benchmarks'])
summary=f'''\n\n## 12L full-feature 最终结果 — {dt.datetime.now(dt.timezone.utc).isoformat()}\n\n**起服成功；连续3次真实4k请求 HTTP200 且输出非空；三档 benchmark 全部成功。GPU 已归还。**\n\n修复提交 `d3d3a84`：DSpark 的 speculative state table 列视图可携带 stride7/8；native Conv1D 要求 stride1。插件仅在 stride 不为1时复制索引，长度为1的视图也保证 stride1。没有关闭特性。\n\n实测配置：12层，TP4/DP2/EP8；DSpark launcher默认开启、7 speculative tokens、默认 synthetic rejection/acceptance length5；SP-MoE=1；DeepEP layered OPT=1/DEVELOP=1；HiSparse RESIDENCY/DEVICE/GATHER=1；GPU KV请求8GiB、4096blocks；native CPU offload8GiB（共享 mmap 每DP组8.59GB），HiSparse pinned host pool8GiB/worker；util0.60；MML200000；端口19044；setsid；MultiConnector 组合 native OffloadingConnector 和 HiSparse，未配置 DecodeBench。实际 GPU KV容量255520 tokens，host-backed decode 已在8个worker执行。\n\n三次验收各4096输入/32输出，按DP0/DP1/DP0顺序连续执行，耗时4.262/3.206/2.896s。单档 benchmark 为1请求、concurrency1、输出1024、ignore_eos、warmup0；下表使用原始JSON值。\n\n{table}\n\n128k档CLI指定131072；bench客户端tokenizer realignment后，原始JSON最终记录131070输入tokens。本报告保留实际计数。DSpark指标按launcher默认synthetic接受配置测得。\n\n{raw}\n\n验收证据：[acceptance.json]({folder}/acceptance.json)、[3次请求]({folder}/three-requests-pass.json)、[启动与路径证据]({folder}/startup-evidence.txt)、[完整日志]({folder}/serve.log)、[精确启动命令]({folder}/command.sh)、[配置]({folder}/config.json)。\n\n清理：无VLLM/serve残留，无KFD PID，8张卡均恢复2MiB used、0%util。[GPU最终状态]({folder}/gpu-after-final.txt)、[清理记录]({folder}/cleanup.json)。wheel与部署树均未修改，未push。\n'''
# Append only: retain the earlier full-model failure and every intermediate entry.
with Path('/pod/workspace/kimi31pro/hisparse_handoff/nmz20_perf.md').open('a') as f:f.write(summary)
(WORK/'docs/nmz20_12l_full_feature.md').write_text('# nmz20 12L full-feature validation\n'+summary)
print(table)
