"""Summarize measured OFF results and ON overhead without rounding inputs."""
import datetime as dt
import json
from pathlib import Path

WORK=Path('/pod/workspace/wt_hisparse_nmz20')
on=Path(json.loads((WORK/'nmz20/full12-latest.json').read_text())['folder'])
off=Path(json.loads((WORK/'nmz20/full12-off-latest.json').read_text())['folder'])
assert json.loads((off/'gpu-final-verification.json').read_text())['verified']
a=json.loads((on/'config.json').read_text())
b=json.loads((off/'config.json').read_text())
assert len(a['benchmarks'])==len(b['benchmarks'])==3
comparisons=[];rows=[];diffrows=[];links=[]
for source,target in zip(a['benchmarks'],b['benchmarks']):
 assert source['label']==target['label'] and source['input_len']==target['input_len']
 x=json.loads(Path(source['result']).read_text());y=json.loads(Path(target['result']).read_text())
 assert target['exit_code']==0 and y['completed']==1 and y['failed']==0
 assert x['total_input_tokens']==y['total_input_tokens'] and x['total_output_tokens']==y['total_output_tokens']==1024
 assert y['output_lens']==[1024]
 baseline=y['mean_tpot_ms'];delta=x['mean_tpot_ms']-baseline;percent=100*delta/baseline
 item=dict(label=target['label'],actual_input_tokens=y['total_input_tokens'],output_tokens=1024,
           on_json=source['result'],off_json=target['result'],on_tpot_ms=x['mean_tpot_ms'],
           off_tpot_ms=baseline,on_minus_off_ms=delta,on_overhead_vs_off_percent=percent)
 comparisons.append(item)
 rows.append(f'| {target["label"]} | {y["total_input_tokens"]} / 1024 | {y["completed"]} / {y["failed"]} | {y["mean_ttft_ms"]/1000:.3f} | {baseline:.3f} | {y["output_throughput"]:.3f} | {y["total_token_throughput"]:.3f} | {y["duration"]:.3f} |')
 diffrows.append(f'| {target["label"]} | {x["mean_tpot_ms"]:.3f} | {baseline:.3f} | {delta:+.3f} | {percent:+.2f}% |')
 links.append(f'- [{target["label"]} OFF 原始JSON]({target["result"]})')
 target.update(actual_input_tokens=y['total_input_tokens'],input_lens=y['input_lens'],output_lens=y['output_lens'])
(off/'config.json').write_text(json.dumps(b,indent=2)+'\n')
(off/'on-off-tpot.json').write_text(json.dumps(comparisons,indent=2)+'\n')
table='| 档位 | 实际输入 / 输出tokens | 成功 / 失败 | TTFT(s) | TPOT(ms/token) | 输出tok/s | 总tok/s | 请求耗时(s) |\n|---|---|---|---|---|---|---|---|\n'+'\n'.join(rows)
diff='| 档位 | ON TPOT(ms) | OFF TPOT(ms) | ON−OFF(ms) | ON相对OFF开销 |\n|---|---|---|---|---|\n'+'\n'.join(diffrows)
summary=f'''\n\n### 12L full-feature residency-OFF 最终结果 — {dt.datetime.now(dt.timezone.utc).isoformat()}\n\nOFF起服、3次真实4k smoke、三档benchmark全部成功。与ON使用相同源码（修复提交d3d3a84）和全部模型、DSpark、SP、DeepEP、KV/host内存及connector配置。仅RESIDENCY/DEVICE/GATHER从1改为0；显式HISPARSE_EAGER=1保留ON的有效eager执行模式。配置差异：[config-diff.json]({off}/config-diff.json)。\n\n每档1请求、concurrency1、真实prefill、1024输出、ignore_eos、temperature0、seed0、warmup0，与ON相同。DSpark保留launcher默认synthetic rejection/acceptance length5。\n\n{table}\n\n### ON vs OFF TPOT\n\n差值定义为 ON−OFF；百分比=(ON−OFF)/OFF×100%，正数表示本次测量中ON更慢。使用原始JSON未舍入的TPOT计算；每档均为单请求测量。三档ON/OFF实际输入及输出token数逐档相同；128k档两轮均记录131070输入tokens（CLI均请求131072，客户端做tokenizer realignment）。\n\n{diff}\n\n'''+ '\n'.join(links)+f'''\n\n机器可读对比：[on-off-tpot.json]({off}/on-off-tpot.json)。[精确启动命令]({off}/command.sh)、[完整服务日志]({off}/serve.log)、[启动证据]({off}/startup-evidence.txt)、[3次请求]({off}/three-requests-pass.json)、[配置]({off}/config.json)。\n\n已清理服务并确认无VLLM/serve及KFD PID，8卡均恢复2MiB used、0%util。[清理记录]({off}/cleanup.json)、[GPU最终状态]({off}/gpu-after-final.txt)。未修改wheel/部署树，未做输出一致性/等价性调查。\n'''
with Path('/pod/workspace/kimi31pro/hisparse_handoff/nmz20_perf.md').open('a') as f:f.write(summary)
(WORK/'docs/nmz20_12l_residency_off.md').write_text('# 12L full-feature residency-OFF\n'+summary)
with Path('/pod/workspace/kimi31pro/hisparse_handoff/nmz20_progress.md').open('a') as f:
 f.write('\n- '+dt.datetime.now(dt.timezone.utc).isoformat()+' — 12L full-feature residency-OFF all3 benchmarks completed1/failed0, 1024 outputs each; same actual input counts asON. TPOT comparison '+json.dumps(comparisons)+'; report nmz20_perf.md. Cleanup verified, GPUs returned.\n')
print(table);print(diff)
