"""Export original P16 scores, diagnostic sweeps and trace evidence without re-scoring."""
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys
import shlex
import zipfile
import hashlib

from openpyxl import Workbook,load_workbook
from openpyxl.styles import Alignment,PatternFill,Font
from openpyxl.utils import get_column_letter

LABELS={'p4off':'4-wave 原布局','p4map':'4-wave 离线重排','p4wmap':'重排＋独立预热对照',
        'p4cmap':'重排＋分块写入','p4bmap':'重排＋65,536 预算','p4gmap':'重排＋扩大 Graph',
        'p4kmap':'重排＋合并 KV 通信','p4imap':'重排＋动态 IndexPool'}
GOALS={'256k':(9100000,410000),'1m':(5300000,300000)}
HERE=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_bytes())
def records(p):
    with p.open() as stream:
        return list(csv.DictReader(stream))
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def fill(color):
    return PatternFill('solid',fgColor=color)
def sheet(book,title,heading,note,header,items,widths,formats=None):
    if not items:
        return
    ws=book.create_sheet(title)
    ws.sheet_view.showGridLines=False
    ws.sheet_view.zoomScale=85
    ws.freeze_panes='C5'
    for i,(name,width) in enumerate(zip(header,widths,strict=True),1):
        ws.column_dimensions[get_column_letter(i)].width=width
        cell=ws.cell(4,i,name)
        cell.font=Font(name='Microsoft YaHei',size=10,color='FFFFFF',bold=True)
        cell.fill=fill('0C6473')
        cell.alignment=Alignment(vertical='center',horizontal='center',wrap_text=True)
    ws.row_dimensions[4].height=34
    for n,t in [(1,heading),(2,note)]:
        ws.merge_cells(start_row=n,start_column=1,end_row=n,end_column=len(header))
        cell=ws.cell(n,1,t)
        cell.fill=fill('133354' if n==1 else 'DDEEF1')
        cell.font=Font(name='Microsoft YaHei',size=15 if n==1 else 11,
                       color='FFFFFF' if n==1 else '153A50',bold=n==1)
        cell.alignment=Alignment(vertical='center',indent=1,wrap_text=True)
        ws.row_dimensions[n].height=34 if n==1 else 42
    for i,row in enumerate(items,5):
        assert len(row)==len(header),(title,len(row),len(header))
        ws.row_dimensions[i].height=26 if title!='测试口径' else 53
        for j,v in enumerate(row,1):
            cell=ws.cell(i,j,v)
            color='EDF5F7' if i%2 else 'FFFFFF'
            if v in ('FAIL','超时'): color='FFE2D8'
            if v in ('WARN','待验证'):color='FFEFBC'
            if v in ('PASS','达标'):color='D2F1E5'
            cell.fill=fill(color)
            cell.font=Font(name='Microsoft YaHei',size=10,color='163952',bold=j==1)
            cell.alignment=Alignment(vertical='center',wrap_text=True,indent=1)
            if formats and j in formats:cell.number_format=formats[j]
    if title!='测试口径':
        ws.auto_filter.ref=f'A4:{get_column_letter(len(header))}{4+len(items)}'

# Fixed comparison cohorts at 07:25 CST. Later tuning runs are separate.
REFERENCES={'256k':'segment_pn1encode_256k_p','1m':'trial_pmapencode_1m_p'}

def compare_days(book,source):
    if not (source/'1217').is_dir():
        return
    summary=[]
    rows=[]
    for bucket,ref in REFERENCES.items():
        old=source/'1217'/ref
        for standard in (True,False):
            code='p4cmap' if bucket=='1m' and standard else 'p4map'
            new=source/f'fix_{code}_{bucket}'
            before,after=[read(p/'result.json') for p in (old,new)]
            assert before['profile']==after['profile']=='hy4-flash-'+bucket
            assert before['role']==after['role']=='p'
            assert before['dataset']==after['dataset']
            assert before['protocol_version']==after['protocol_version']
            assert before['repeat']==after['repeat']==2
            for field in ('hardware.gpu_count','precision.weights','precision.kv_cache','engine.vllm_version'):
                assert before['declared'][field]==after['declared'][field]
            assert before['baseline_metrics']['card_count']==after['baseline_metrics']['card_count']==16
            a,b=before,after
            if standard:
                assert a['baseline_metrics']['tier']==b['baseline_metrics']['tier']
                show={a['baseline_metrics']['tier']}
                status=[next(c['status'] for c in d['checks'] if c['id']=='C9') for d in (a,b)]
            else:
                a=read(old/'extended.json')
                b=read(new/'extra_p/extended.json')
                assert a['client_sha256']==b['client_sha256']
                assert a['original_sha256']==digest(old/'result.json')
                assert b['original_sha256']==digest(new/'result.json')
                show={16,32} if bucket=='256k' else {12}
                status=['独立摸底']*2
            xt,yt=[{t['concurrency']:t for t in d['tiers']} for d in (a,b)]
            assert xt.keys()==yt.keys() and show.issubset(xt)
            for c,x in sorted(xt.items()):
                y=yt[c]
                assert x['num_prompts']==y['num_prompts']
                r1,r2=x['qpm']/60,y['qpm']/60
                row=[bucket.upper(),'标准' if standard else '扩展',c,r1,r2,r2/r1-1]
                for key,goal in zip(('single_card_input_tpm','single_card_uncached_input_tpm'),GOALS[bucket],strict=True):
                    row.extend((x[key]/goal,y[key]/goal,(y[key]-x[key])*100/goal))
                row.extend([x['mean_ttft_ms'],y['mean_ttft_ms'],*status,LABELS[code],x['num_prompts'],
                            x['prefix_hit'],y['prefix_hit'],ref,new.name])
                rows.append(row)
                if c in show:
                    summary.append(row)
    head=['桶','口径','并发','17 日 RPS','18 日 RPS','RPS 变化','原输入达成','新输入达成','输入变化\n百分点',
          '原未命中达成','新未命中达成','未命中变化\n百分点','原 TTFT ms','新 TTFT ms','原整组 C9','新整组 C9','18 日实验','每轮请求',
          '原前缀命中','新前缀命中','17 日目录','18 日目录']
    formats={4:'0.0000',5:'0.0000',6:'+0.00%;-0.00%;0.00%',9:'+0.00;-0.00;0.00',12:'+0.00;-0.00;0.00',13:'#,##0.00',14:'#,##0.00'}
    formats.update({k:'0.00%' for k in [7,8,10,11,19,20]})
    for name,items,note in [('昨今对比',sorted(summary,key=lambda r:r[1]!='标准'),
        '截至 12 月 18 日 07:25。两天原客户端选中同档。扩展行仅供定位。C9 反映整组重复性，吞吐达成率按单卡计算。两天有多项配置差异，不能将变化归因到单个算子。'),
        ('昨今全档',rows,'同桶同档对比。17 日使用 g1b0abc，18 日使用 ef0832 的 4-wave 路径。1M 标准档与扩展档使用不同实验，见实验列。扩展不参与标准档判定。')]:
        sheet(book,name,'HY4-Flash W4A8   /   16 卡单 P   /   12 月 17 日与 18 日同并发实测',note,head,items,
              [11,10,9,13,13,12,13,13,13,14,14,13,14,14,13,13,25,12,14,14,34,26],formats)
        tab=book[name]
        tab.freeze_panes='D5'
        for row in range(5,5+len(items)):
            for col in (6,9,12):
                cell=tab.cell(row,col)
                cell.fill=fill('D2F1E5' if cell.value>0 else 'FFE2D8')

def build(source,dest):
    book=Workbook()
    book.remove(book.active)
    compare_days(book,source)
    best=[];perf=[];pair=[];latency=[];trace=[];extra=[];warms=[];notes=[];sources=[]
    paths=[]
    for bucket,(total,uncached) in GOALS.items():
        group=bucket.upper()
        for code,label in LABELS.items():
            root=source/f'fix_{code}_{bucket}'
            if not (root/'summary_16.csv').is_file():continue
            paths.append(root)
            full=read(root/'result.json')
            assert full==read(root/'p_only/result.json')
            m=full['baseline_metrics']
            active=read(root/'p16_control.json')
            assert m['card_count']==16 and full['profile']=='hy4-flash-'+bucket
            if code=='p4cmap':assert read(root/'chunks_active.json')['verified']
            c9,=[x for x in full['checks'] if x['id']=='C9']
            measured=records(root/'latency.csv')
            ok,failed,pre=[sum(int(float(r[k])) for r in measured) for k in ('completed','failed','preemptions')]
            sel,=[t for t in full['tiers'] if t['concurrency']==m['tier']]
            a,b=m['single_card_input_tpm'],m['single_card_uncached_input_tpm']
            best.append([group,label,m['tier'],sel['qpm']/60,m['mean_ttft_ms'],a,a/total,b,b/uncached,ok,failed,pre,
                         c9['status'],str(full['submission_grade']),'达标' if m['mean_ttft_ms']<7000 and a>=total and b>=uncached else '未达标'])
            for t in full['tiers']:
                perf.append([group,label,t['concurrency'],t['qpm']/60,t['mean_ttft_ms'],t['p99_ttft_ms'],
                     t['prefix_hit'],t['single_card_input_tpm'],t['single_card_uncached_input_tpm'],
                     t['mean_input_tokens'],t['mean_output_tokens'],full['repeat']])
            jit={x['tier']:x['names'] for x in records(root/'jit_windows.csv')} if (root/'jit_windows.csv').exists() else {}
            for r in measured:
                latency.append([group,label,r['tier'],int(r['completed']),int(r['failed']),float(r['rps']),float(r['client_ttft_ms']),
                                float(r['queue_ms']),float(r['prefill_ms']),float(r['prefix_hit']),int(float(r['preemptions'])),jit.get(r['tier'],'')])
            if (root/'matched.csv').exists():
                for r in records(root/'matched.csv'):
                    pair.append([group,int(r['C']),*[float(r[k]) for k in
                       ('RPS_base','RPS_chunk','RPS_pct','TTFT_ms_base','TTFT_ms_chunk','TTFT_ms_pct',
                        'P99_ms_base','P99_ms_chunk','P99_ms_pct')]])
            if (root/'extra_p/extended.json').exists():
                e=read(root/'extra_p/extended.json')
                assert e['original_sha256']==digest(root/'result.json')
                for t in e['tiers']:
                    a,b=t['single_card_input_tpm'],t['single_card_uncached_input_tpm']
                    extra.append([group,label,t['concurrency'],t['qpm']/60,t['mean_ttft_ms'],t['p99_ttft_ms'],a,a/total,b,b/uncached,
                                  t['spread'],'达标' if t['mean_ttft_ms']<7000 else '超时'])
            if (root/'preheat/review.json').exists():
                for h in read(root/'preheat/review.json')['rows']:
                    warms.append([group,label,h['name'],h['c'],h['n'],h['ttft_ms'],h['hit'],h['failed'],h['ttir_delta'],h['preemptions']])
            if (root/'p_groups.csv').exists():
                stats={r['group']:float(r['ms_step']) for r in records(root/'p_groups.csv')}
                times=records(root/'p_coverage.csv')
                assert len(times)==16
                def ms(k,n):return mean(float(x[k]) for x in times)/n/1000
                ids=records(root/'id_calls.csv') if (root/'id_calls.csv').exists() else []
                def med(k):return median(float(x[k]) for x in ids)/1000 if ids else None
                ar=[r for r in records(root/'arrival.csv') if r['kind']=='Int'] if (root/'arrival.csv').exists() else []
                def arr(k):return mean(float(x[k]) for x in ar) if ar else None
                steps=int(times[0]['steps'])
                assert all(int(x['steps'])==steps for x in times)
                trace.append([group,label,steps,ms('span_us',steps),ms('idle_us',steps),ms('between_us',steps-1),
                              *[stats.get(k) for k in ['MegaMoE/MLS-4w','MLA','MQA','ihc1']],med('ids_host_window_us'),med('pre_hash_us'),
                              arr('call_range_ms'),arr('mean_device_ms'),arr('before_last_cpu_ms'),sum(int(x['hipGraphLaunch_in_trace']) for x in times)])
            sources.append([group,label,root.name,active['control'],active['release'],full['dataset']['fingerprint'],m['tier_selection']])
    pct='0.00%';rate='0.0000';num='#,##0.00';change='+0.00"%" ;-0.00"%" ;0.00"%"'
    sheet(book,'单 P 结果','HY4-Flash W4A8   /   单节点 16 卡   /   单 P 实测',
          '2026-12-18  ·  BW1301_LC gfx938，PCP16、EP16、TP1，40960 预算为对照。标准档使用客户 pdbench 的选档。自检状态与客户吞吐门槛分列。精度未验证。',
          ['桶','实验','选档 C','整机 RPS','平均 TTFT\nms','单卡输入 TPM','输入达成','单卡未命中 TPM','未命中达成','成功','失败','抢占','C9','kit 可提交标志','客户门槛'],best,
          [11,26,10,13,14,18,13,19,14,10,9,9,11,15,13],{4:rate,5:num,6:num,7:pct,8:num,9:pct})
    sheet(book,'分块写入对照','同档对照   /   长输入 ID 分块写入',
          '两组使用相同客户命令、输入指纹和离线映射，按相同并发比较。变化为分块组相对对照组的增减百分比。TTFT 和 P99 越低越好。每档两轮，未估计统计置信区间。',
          ['桶','并发 C','原 RPS','新 RPS','RPS 变化','原 TTFT ms','新 TTFT ms','TTFT 变化','原 P99 ms','新 P99 ms','P99 变化'],pair,
          [12,11,15,15,15,17,17,15,16,17,16],{3:rate,4:rate,5:change,6:num,7:num,8:change,9:num,10:num,11:change})
    sheet(book,'标准档','标准并发   /   两轮统计','聚合值直接来自客户 result.json。P 返回 1 个 token，包含首 token 生成。前缀命中率取服务端计数器。',
          ['桶','实验','并发 C','整机 RPS','TTFT ms','P99 ms','前缀命中','单卡输入 TPM','单卡未命中 TPM','实际输入均值','输出','轮数'],perf,
          [11,26,11,14,14,15,15,19,20,17,10,10],{4:rate,5:num,6:num,7:'0.0000%',8:num,9:num,10:num})
    sheet(book,'逐轮与编译','正式请求   /   排队、处理和编译',
          '服务端队列和 prefill 由计数器差分得出，窗口可能包含每轮 10 条预热。最后一列列出计时期新增的 TTIR 文件，不能直接等价为编译耗时。',
          ['桶','实验','轮次','成功','失败','RPS','客户端 TTFT ms','排队 ms','prefill ms','命中','抢占','新增 TTIR'],latency,
          [11,25,13,9,9,13,18,13,14,13,10,34],{6:rate,7:num,8:num,9:num,10:'0.0000%'})
    sheet(book,'扩展并发','高并发摸底   /   不计入标准档',
          '单独采集，沿用客户生成器与请求参数、独立后缀。每档两轮，每轮 10×C 条。末列只检查平均 TTFT < 7,000 ms。两项 TPM 仍需分别判断。',
          ['桶','实验','并发 C','整机 RPS','TTFT ms','P99 ms','输入 TPM/卡','达成','未命中 TPM/卡','达成','最大波动','平均延迟'],extra,
          [11,25,11,13,14,14,18,13,20,13,13,14],{4:rate,5:num,6:num,7:num,8:pct,9:num,10:pct,11:pct})
    sheet(book,'独立预热','正式压测前的独立预热','每组单独使用相同的独立后缀池，复用设计共享前缀。每个 C 先跑两轮，根据响应、编译和抢占再决定第 3 轮。正式客户命令每轮另含 10 条预热。',
          ['桶','实验','阶段','并发 C','请求','平均 TTFT ms','命中率','失败','新增 TTIR','抢占'],warms,
          [11,27,16,12,12,21,16,11,14,13],{6:num,7:'0.0000%'})
    sheet(book,'Trace','独立 torch.profiler   /   毫秒',
          '16 卡各采 5 步，算子和步间均值仅统计有请求的步骤。写入准备、至哈希取有效样本中位数。提交极差取每步最早到最晚的差。区间互有重叠，不能相加。',
          ['桶','实验','有效步','GPU 步长','步内空档','步间空档','MegaMoE','MLA','MQA','iHC 前段','写入准备','步首至哈希','提交极差','ID 通信','末卡提交前','Graph 次数'],trace,
          [11,25,10,13,12,12,13,12,12,12,13,14,12,12,14,12],{k:num for k in range(4,16)})
    sheet(book,'原始目录','版本和原始记录','部署目录在 pod2c2 的 /model_copy/chenhw5_hy4_night_20261216 下。实验配置在 p 下，原版结果在 kit_桶/out/p_only 下。详见原始记录压缩包。',
          ['桶','实验','实验目录','预算控制','DeepGEMM 版本','数据指纹','选档方法'],sources,[10,26,27,16,46,21,24])
    notes=[['门槛','256K','平均 TTFT < 7,000 ms，单卡输入 ≥ 9,100,000 TPM，未命中 ≥ 410,000 TPM。名义输入 103,680，其中共享 98,960。'],
           ['门槛','1M','平均 TTFT < 7,000 ms，单卡输入 ≥ 5,300,000 TPM，未命中 ≥ 300,000 TPM。名义输入 306,688，其中共享 288,912。'],
           ['算法','吞吐','RPS = 客户 QPM ÷ 60。单卡输入 TPM = 输入 TPM ÷ 16。单卡未命中 TPM = 输入 TPM ×（1 − 前缀命中率）÷ 16。按两轮结果聚合。'],
           ['控制','版本','服务端 vLLM 0.33，客户客户端 0.24.0，W4A8，fp8_ds_mla KV。原包 ef0832 通过环境变量固定 4-wave INT8。单 P 无 DFly，无远程 KV。'],
           ['范围','可信度','C9 最大波动超过 1% 为 WARN，超过 3% 为 FAIL。保留全部失败和告警。kit 可提交标志只反映工具自检。客户原文的 FP8 权重与本次用户指定的 W4A8 有差异。'],
           ['限制','归因','每轮并发不等于卡上批量。对照的 trace 形状应核对 id_steps.csv。准备区间会随代码移动，需同时比较步首到哈希、整体吞吐和尾延迟。'],
           ['限制','正确性','CPU 逐 token 回放、KV 缓存逐字节检查和独立算子误差检查只覆盖各专项，客户 accuracy 字段仍为 unverified。未进行全模型精度验收。']]
    sheet(book,'测试口径','使用范围和限制','内部调优记录。延迟与吞吐均为客户标准测试或明确标出的独立扩展实测。', ['类别','项目','说明'],notes,[16,18,106])
    dest.mkdir(parents=True,exist_ok=True)
    out=dest/'HY4-Flash_P16_1218.xlsx'
    book.save(out)
    with out.open('rb') as f:
        check=load_workbook(f)
        assert check['单 P 结果'].max_row==4+len(paths) and len(perf)==8*len(paths)
    print(len(paths),len(perf),len(pair),len(latency),len(extra))
    return paths


def package(source,dest,paths):
    output=dest/'HY4-Flash_P16_1218_raw.zip'
    hashes={}
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        def add(key,b):
            if isinstance(b,Path):
                b=b.read_bytes()
            if isinstance(b,str):
                b=b.encode()
            if key in hashes:raise ValueError(key)
            hashes[key]=hashlib.sha256(b).hexdigest()
            z.writestr(key,b)
        if (source/'1217').is_dir():
            for folder in REFERENCES.values():
                for file in ('result.json','extended.json','runtime.json'):
                    ref=Path('1217')/folder/file
                    add(ref.as_posix(),source/ref)
        for p in paths:
            name=p.name
            for f in p.iterdir():
                if not f.is_file():continue
                if f.suffix=='.csv' or f.name in ('result.json','progress.json','p16_control.json','state.json',
                        'numa_check.json','prompt_activation.json','chunks_active.json','packed_active.json','gaps.json',
                        '256k.log','1m.log','extra_p.log','preheat.log','cold.json'):
                    if f.name=='state.json':
                        state=read(f)
                        # Store the tested flags and directories, excluding unrelated runtime variables.
                        state['environment']={k:v for k,v in state['environment'].items()
                                              if k.startswith(('HY4_','HCU_HY4_','DG_','W4A8_','HCU_VLLM_HY4_'))}
                        add(name+'/'+f.name,json.dumps(state,ensure_ascii=False,indent=2))
                    else:
                        add(name+'/'+f.name,f)
            for group in ('p_only','extra_p','preheat','trace_check'):
                for f in sorted((p/group).rglob('*')):
                    if f.is_file() and not f.is_symlink() and f.suffix in ('.json','.csv','.txt') and f.name!='diagnostic.json':
                        add(name+'/'+f.relative_to(p).as_posix(),f)
            status=read(p/'progress.json')
            opts=status['options']
            assert set(opts).issubset({'PYTHONDONTWRITEBYTECODE','HY4_FLASH_MAP_MODE','HY4_P_N1','PYTHONPATH',
                'HY4_P_STORAGE_FIX','PATH','TOKENIZERS_PARALLELISM','HY4_PARALLEL_PROMPT','HY4_FLASH_MAP_SOURCE',
                'HY4_FLASH_MAP_SHA256','DG_W4A8_MLS_DECODE','DG_W4A8_MLS_DECODE_BF16','HCU_HY4_FLASH_P_PACKED_IDS',
                'HCU_HY4_FLASH_P_KV_GATHER_656','HY4_WIDE_P_GRAPH','HCU_HY4_FLASH_PCP16_65K'})
            cmd=shlex.join(read(p/'state.json')['argv'])
            add(name+'/service_argv.txt','\n'.join(f'{k}={shlex.quote(str(v))}' for k,v in sorted(opts.items()))
                +'\n\n'+cmd+'\n')
            traces=[f.name+'  '+digest(f) for f in sorted((p/'profiles/p16').glob('*.pt.trace.json.gz'))]
            add(name+'/trace_index.txt','/model_copy/chenhw5_hy4_night_20261216/'+name+
                '/p/profiles/p16/\n'+'\n'.join(traces)+'\n')
        for folder in ('kv16_check_1797536620374698652','mls_check_1797536508029834987','mls_check_1797536418393370518'):
            for f in sorted((source/folder).glob('*.json*')):
                add('diagnostic/'+folder+'/'+f.name,f)
        for file in ('replay312b.csv','mls_compare.csv'):
            if (source/file).is_file():add('diagnostic/'+file,source/file)
        for file in ('night_review.py','shape_preheat.py','token_ids/compare_127.py','token_ids/trace_writes.py',
                     'token_ids/_hy4_ids.c','token_ids/build.py','token_ids/overlay.py','controller.py','run_candidate.py',
                     'mls16/collective.py','mls16/arrival.py','mls16/exchanges.py','p_budget/kv_exchange.py',
                     'p_budget/kv_probe.py','p_graph_policy.py','p_hotspots.py','four_review.py','extend_p.py'):
            add('source/'+file,HERE/file)
        add('README.txt','HY4-Flash Channel INT4 W4A8 单 P 16 卡\n'
            '1217 目录含昨日同档对照和配置。首页对照固定截至 12 月 18 日 07:25。原始客户成绩见各组 p_only/result.json。汇总使用 QPM 除 60，所有档均保留。preheat 是额外预热，extra_p 是独立扩展。'
            'trace_index.txt 记录 127 上 16 个原始文件位置与 SHA256。service_argv.txt 是当时的参数快照，路径绑定到原实验目录。'
            '测试由已有 pod2c2 控制器启动，独立预热与原版 pdbench 分开记录。请勿用相同实验名覆盖归档。'
            '\n在解压目录复核表格，使用 Python 3.11 和 openpyxl，执行 python3 source/night_review.py . report\n'
            'accuracy 未验证。探针是独立测试，不能作为整机精度结论。原包自动选路 0x29 仍需单独定位。\n')
        z.writestr('SHA256SUMS',''.join(f'{h}  {k}\n' for k,h in sorted(hashes.items())))
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
    print(output.stat().st_size,len(hashes))

if __name__=='__main__':
    src=Path(sys.argv[1])
    dst=Path(sys.argv[2])
    cases=build(src,dst)
    if '--package' in sys.argv[3:]:
        package(src,dst,cases)
