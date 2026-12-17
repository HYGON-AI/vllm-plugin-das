"""Summarize unmodified customer kit outputs from separate P/D scans and diagnostics."""
import csv
import json
import sys
import zipfile
from pathlib import Path
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,Alignment,PatternFill
from openpyxl.utils import get_column_letter as col
from report_internal import assess
import capacity_view as cv
import trace_view as tv

root=Path(sys.argv[1]).resolve()
book=Workbook()
book.remove(book.active)
navy='163154'
text='173450'
white='FFFFFF'
num='#,##0'
dec='0.000'
pc='0.00%'
hit='0.0000%'
def cell(ws,r,c,v,bg,fg=text,bold=False,size=10,align='left',wrap=False,fmt=None):
    obj=ws.cell(r,c,v)
    obj.font=Font(name='Microsoft YaHei',size=size,bold=bold,color=fg)
    obj.alignment=Alignment(horizontal=align,vertical='center',wrap_text=wrap,indent=1)
    obj.fill=PatternFill('solid',fgColor=bg)
    if fmt:
        obj.number_format=fmt
    return obj

def sheet(name,headline,sub,names,widths,formats):
    ws=book.create_sheet(name)
    ws.sheet_view.showGridLines=False
    ws.sheet_view.zoomScale=85
    ws.freeze_panes='D5'
    for i,w in enumerate(widths,1):
        ws.column_dimensions[col(i)].width=w
    ws.widths_list=widths
    ws.formats_list=formats
    assert len(widths)==len(formats)==len(names.split('|'))
    for r,v,h,bg,fg,bold,size in [(1,headline,36,navy,white,True,15),(2,sub,42,'E6EDF7',text,False,10)]:
        ws.merge_cells(start_row=r,end_row=r,start_column=1,end_column=len(widths))
        ws.row_dimensions[r].height=h
        cell(ws,r,1,v,bg,fg,bold,size,wrap=True)
    ws.row_dimensions[3].height=6
    ws.row_dimensions[4].height=28
    for i,label in enumerate(names.split('|'),1):
        cell(ws,4,i,label,'245D73',white,True,align='center')
    ws.print_title_rows='1:4'
    ws.sheet_properties.pageSetUpPr.fitToPage=True
    ws.page_setup.orientation='landscape'
    ws.page_setup.fitToWidth=1
    ws.page_setup.fitToHeight=0
    return ws

def row(ws,values,emph=(),height=24):
    r=ws.max_row+1
    assert len(values)==len(ws.formats_list)
    ws.row_dimensions[r].height=height
    for i,(v,fmt) in enumerate(zip(values,ws.formats_list),1):
        bg='F0F5F8' if r%2==0 else 'FFFFFF'
        fg=text
        if i in emph:
            bg='DAF3E9' if v in ('通过','达到','PASS') else 'FFECCB'
            fg='026144' if bg=='DAF3E9' else '944A08'
        cell(ws,r,i,'—' if v is None else v,bg,fg,i in emph,align='right' if fmt else 'left',
             wrap=height>25,fmt=fmt)

s=sheet('内部对照','Hy4-Flash W4A8  |  独立 P、D 性能对照  ·  127 单机 16 卡',
    '单 P 按 TTFT < 7,000 ms 选输入 TPM 最高档。单 D 按内部 TPOT ≤ 25 ms 选连续通过的最高档。客户原工具 D 要求 ≤ 6.67 ms，原始判定单列。仅供内部优化，未测 FP8 权重。各项同时通过才满足基准。',
    '分桶|角色|试验|单卡指标|并发|RPS|均值 ms|延迟要求|实测 TPM|目标 TPM|达成比例|吞吐要求|工具自检',
    [10,9,23,17,9,11,14,14,16,15,14,13,15],[None]*4+[num,dec,dec,None,num,num,pc,None,None])
t=sheet('并发扫描','每个并发档的两轮汇总','数值直接取客户工具 tiers。RPS 为 QPM ÷ 60。输入和未命中只展示单 P，输出只展示单 D。表中均值与两轮原始记录分开保留。命中率较临界时要查各轮。',
    '分桶|角色|试验|并发|RPS|TTFT ms|TPOT ms|命中率|草稿接受率|输入 TPM/卡|未命中 TPM/卡|输出 TPM/卡|内部延迟|工具延迟',
    [10,9,23,10,12,14,14,15,16,17,18,16,13,13],[None]*3+[num,dec,dec,dec,hit,hit,num,num,num,None,None])
r=sheet('逐轮记录','客户端正式测量与服务端计数','客户端行仅含正式请求。服务端指标含该轮预热。TTFT 减排队和预填的余量可能包含分词、请求传递和返回时间。单 D 的服务端计数使用真实 KV，回访阶段不混入正式记录。',
    '分桶|角色|试验|轮次|成功|失败|RPS|TTFT ms|TPOT ms|队列 ms|预填 ms|其他 ms|命中率|抢占',
    [10,9,23,13,10,10,12,14,14,14,14,14,15,10],[None]*4+[num,num,dec,dec,dec,dec,dec,dec,hit,num])
c=sheet('检查项','客户原始结果与对外限制','保留自检失败和警告。耗时超过工具阈值的档位另见并发扫描。W4A8 自量化权重，DFly5 模拟接受率目标 70%。全套结果不能代替客户公开 FP8 权重的正式提交。',
    '分桶|角色|试验|正式成功|失败|原工具选档|自检|详细记录',
    [10,9,23,14,11,15,14,80],[None]*3+[num,num,None,None,None])
o=sheet('算子与空隙','计分后的原始采样窗口  |  单 D 比较请看「D 同步窗口」','每列为 16 张卡累计耗时的每卡平均值，单位为毫秒。采样启停不同步会放大 Gloo 重叠和空隙，特别是 1M 单 D。各流可能重叠，不能相加。',
    '分桶|角色|试验|窗口|空隙 ≥1ms|重合 Gloo|MLA|MQA|MegaMoE|dispatch|combine|iHC 1|iHC 2|BF16 填充|复制',
    [10,9,23,14,16,16,13,13,15,13,13,12,12,15,13],[None]*3+[dec]*12)
z=sheet('D 同步窗口','单 D  |  16 卡均有记录的完整步间隔，每步平均 ms',
    '按每步第 41 次 DeepEP combine 结束时间对齐，跨卡偏差上限 0.2 ms。只取连续且 16 卡齐全的区间。样本很短，仅用于定位。Gloo 与长空隙重叠，不能直接视为通信耗时。',
    '分桶|角色|试验|共同区间数|每步 ms|设备活动|空隙 ≥1ms|重合 Gloo|MLA|MQA|dispatch|combine|iHC 1|iHC 2|BF16 填充|复制',
    [10,9,23,15,14,14,16,16,12,12,14,14,12,12,14,13],[None]*3+[num]+[dec]*12)
a=sheet('记录来源','测试口径和追溯路径','2026-12-16 夜间预约。P 为 PCP16、EP16、MegaMoE，D 为 DP16、EP16、DeepEP LL、DFly5。P、D 分时独立运行。仅用 127。计分口径以实际使用的 16 卡归一化，TP 为 1。',
    '分桶|角色|试验|条目|说明',[10,9,23,22,110],[None]*5)
bounds,groups=cv.views(sheet,num,dec,pc,hit)
views=tv.sheets(sheet,num,dec,pc)
kv_sheet=sheet('KV采样','KV 容量与抢占  |  按服务端日志采样，P、D 分时运行',
    '只取每轮指标抓取时间之间的整秒，含预热。显示每个引擎定期记录的最大值，可能错过瞬时峰值。0% 不代表未使用缓存。等待时占用只在该引擎同时采到等待请求时统计，空白表示无该样本。抢占来自整轮计数差。',
    '分桶|角色|试验|轮次|日志条数|引擎数|KV 使用率最高|同时运行最多|同时等待最多|等待时 KV 最高|抢占次数',
    [10,9,26,14,14,12,18,17,17,20,13],[None]*4+[num,num,pc,num,num,pc,num])
identifiers={}
labels={'base1m_p':'原配置','base256k_d':'原配置','base1m_d':'动态 IndexPool',
        'fix_pfix_256k_p':'图内存修复','segment_psegment_1m_p':'图修复，原分词',
        'segment_psegment_256k_p':'模板入口实验','segment_pencode_1m_p':'修复与在线分词',
        'segment_pencode_256k_p':'修复与在线分词','segment_dencode_1m_d':'在线分词',
        'segment_dencode_256k_d':'在线分词',
        'segment_pwideencode_256k_p':'在线分词与加宽图',
        'fix_pmlsencode_256k_p':'在线分词与 CPU 就近绑定，MegaMoE MLS ef0832',
        'segment_pn1encode_256k_p':'在线分词与 CPU 就近绑定',
        'segment_pn1wideencode_256k_p':'加宽图与 CPU 就近绑定',
        'segment_pn1encode_1m_p':'在线分词与 CPU 就近绑定',
        'segment_pn1wideencode_1m_p':'加宽图与 CPU 就近绑定',
        'segment_pwideencode_1m_p':'在线分词与加宽图',
        'segment_pcompactencode_1m_p':'MQA 压紧试验',
        'trial_pwide_256k_p':'加宽图',
        'trial_pmap_256k_p':'离线 EPLB 无副本',
        'trial_pmap_1m_p':'离线 EPLB 无副本',
        'trial_pmapencode_256k_p':'在线分词与离线 EPLB',
        'trial_pmapencode_1m_p':'在线分词与离线 EPLB',
        'trial_dmap_256k_d':'离线 EPLB 无副本',
        'trial_dmap_1m_d':'离线 EPLB 无副本',
        'render_prender_256k_p':'四个渲染线程','render_prender_1m_p':'四个渲染线程',
        'graph_dgraph_256k_d':'草稿图实验',
        'segment_pwideencode_256k_r2_p':'在线分词与加宽图',
        'trial_dpair_256k_d':'DFly 双 RMSNorm 融合',
        'trial_dpair_1m_d':'DFly 双 RMSNorm 融合'}
for path in sorted(root.glob('*/result.json')):
    folder=path.parent
    source=folder.name
    result=json.loads(path.read_text())
    report=assess(result)
    side=report['role']
    p=side=='p'
    name=report['profile'].split('-')[-1].upper()
    ids=[name,side.upper(),labels.get(source,source)]
    best=report['internal_eligible_point']
    if best:
        for key,v in best['values'].items():
            val={'single_card_input_tpm':'总输入','single_card_uncached_input_tpm':'未命中输入','single_card_output_tpm':'输出'}[key]
            f=best['target_fraction'][key]
            row(s,ids+[val,best['tier'],best['rps'],best['delay_ms'],'通过' if best['internal_latency'] else '未通过',v,round(v/f),f,'达到' if f>=1 else '未达到','PASS' if report['kit_grade'] else '未通过'],(8,12,13))
    else:
        row(s,ids+['无通过档']+[None]*3+['未通过']+[None]*4+['未通过'],(8,13))
    for x,y in zip(sorted(result['tiers'],key=lambda z:z['concurrency']),report['tiers']):
        assert x['concurrency']==y['tier']
        row(t,ids+[y['tier'],y['rps'],x['mean_ttft_ms'],None if p else x['mean_tpot_ms'],y['hit'],y['mtp'],
            x['single_card_input_tpm'] if p else None,x['single_card_uncached_input_tpm'] if p else None,
            None if p else x['single_card_output_tpm'],'通过' if y['internal_latency'] else '未通过',x['verdict']],(13,14))
    with (folder/'latency.csv').open() as h:
        lines=list(csv.DictReader(h))
    assert len(lines)==sum(len(y['repeat']) for y in result['tiers'])
    identifiers[source]=ids
    if (folder/'kv_samples.json').is_file():
        kv=json.loads((folder/'kv_samples.json').read_text())
        assert kv['case']==source and set(kv['tiers'])=={x['tier'] for x in lines}
        assert kv['preemptions']==sum(int(x['preemptions']) for x in lines)
        for entry in lines:
            measure=kv['tiers'][entry['tier']]
            def pct(key):
                return None if measure[key] is None else measure[key]/100
            row(kv_sheet,ids+[entry['tier'],measure['n'],measure['engines'],pct('max_kv_pct'),
                measure['max_running'],measure['max_waiting'],pct('max_kv_while_waiting'),int(entry['preemptions'])])
    points={x['tier']:x for x in report['tiers']}
    if points:
        for x in result['tiers']:
            tier=x['concurrency']
            if tier==max(points):
                row(bounds,ids+cv.budget(x,points[tier]))
            groups[source][tier]=cv.repeated(x,points[tier],lines)
    dvals={}
    if not p:
        with (folder/'dp_work.csv').open() as h:
            dvals={x['stage']:x for x in csv.DictReader(h)}
    for x in lines:
        def v(k):
            return float(x[k]) if x[k] else None
        row(r,ids+[x['tier'],int(x['completed']),int(x['failed']),v('rps'),v('client_ttft_ms'),
            None if p else float(dvals[x['tier']]['client_mean_tpot_ms']),
            v('queue_ms'),v('prefill_ms'),v('residual_ms'),v('prefix_hit'),int(x['preemptions'])])
    total=sum(int(x['completed']) for x in lines)
    errors=sum(int(x['failed']) for x in lines)
    b=result.get('baseline_metrics') or {}
    failures=[y for y in result['checks'] if y['status']!='PASS']
    for failure in failures or [dict(id='全项',status='PASS',detail='自动检查全部通过')]:
        detail=failure['detail']
        if failure['id']=='C5' and not p:
            detail='低于 99.9% 的轮次  '+', '.join(f"{x['tier']} {float(x['prefix_hit']):.5%}" for x in lines if float(x['prefix_hit'])<.999)
        row(c,ids+[total,errors,str(b.get('tier','无')),failure['id']+' '+failure['status'],detail],height=48)
    if p:
        tv.add(views,row,folder,ids)
    trace=folder/'breakdown.json'
    if trace.exists():
        j=json.loads(trace.read_text())
        assert j['gaps']['ranks']==16
        m=j['mean_per_device_ms_or_calls']
        row(o,ids+[m['span'],m['gaps1ms'],j['gaps']['gloo_overlap_ms']]+[m.get(k) for k in
            ['MLA','MQA','MegaMoE','dispatch','combine','ihc1','ihc2','BF16-fill','copy']])
    if not p and (folder/'alignment.json').is_file():
        alignment=json.loads((folder/'alignment.json').read_text())
        assert alignment['ranks']==16 and alignment['end_skew_limit_us']==200
        vals=alignment['mean_per_step_ms']
        row(z,ids+[alignment['intervals_per_rank']]+[vals.get(k) for k in [
            'span','active','gaps1ms','gloo_overlap_ms','MLA','MQA','dispatch','combine',
            'ihc1','ihc2','BF16-fill','copy']])
        row(a,ids+['各步采到的卡数',str(alignment['boundary_rank_counts'])+'，见 '+source+'/alignment.json'],height=32)
    if source=='segment_psegment_1m_p':
        row(a,ids+['对照说明','原模板分词开关未命中在线路径，保留图修复和 TOKENIZERS_PARALLELISM=false，作为 1M 第二轮对照。'],height=43)
    if source.startswith(('trial_pmap_', 'trial_dmap_', 'trial_pmapencode_')):
        from placement_report import audit
        plan=audit(folder,side,name.lower())
        assert plan['sha256']==json.loads((folder/'progress.json').read_text())['options']['HY4_FLASH_MAP_SHA256']
        row(a,ids+['离线 EPLB',f"每卡 32 个专家，重排 {plan['layers_changed']} 层。按各层最忙卡计，采样峰均比 {plan['observed_peak_ratio']:.3f}，重排后估算 {plan['projected_peak_ratio']:.3f}。估算不代表实测提速。"],height=46)
        row(a,ids+['映射 SHA256',plan['sha256']],height=30)
    if (folder/'runtime.json').is_file():
        launch=json.loads((folder/'runtime.json').read_bytes())
        assert p and launch['tag']+'_p'==source and launch['gpus']==','.join(map(str,range(16)))
        assert launch['flags']['prefill-context-parallel-size']=='16' and launch['ep']
        assert not launch['dfly'] and launch['flags']['moe-backend']=='deep_gemm_mega_moe'
        assert launch['offline_eplb_sha256']==json.loads((folder/'progress.json').read_text())['options'].get('HY4_FLASH_MAP_SHA256')
        row(a,ids+['P 启动参数','单 P，PCP16、EP16、MegaMoE，无 DFly。保留 Mooncake 生产端配置，客户端直连 P。详见 '+source+'/runtime.json'],height=46)
    if source.startswith('segment_pn1'):
        numa=json.loads((folder/'numa_check.json').read_text())
        assert numa['verified'] and len(numa['sample'])==16
        assert not any(v['changes'] for v in numa['sample'].values())
        row(a,ids+['CPU 亲和性','16 卡按实际 PCI 地址选域，计分期主线程采样核对通过。无显式内存绑定。'],height=44)
    if 'compactencode_' in source:
        compact=json.loads((folder/'compact_activation.json').read_text())
        strides=compact['worker_stride']
        complete=compact['verified'] and set(strides)=={str(i) for i in range(16)}
        note='16 卡均记录过紧凑页路径，不能说明覆盖所有批次。' if complete else '未验证全部 16 卡命中，不能归因。'
        row(a,ids+['MQA 路径',note+' 步幅记录见 '+source+'/compact_activation.json'],height=44)
    if 'encode_' in source:
        seen=json.loads((folder/'prompt_activation.json').read_text())
        assert seen['verified']
        row(a,ids+['上线校验',' '.join(seen['evidence'])],height=44)
    row(a,ids+['工具原始结果',source+'/result.json'],height=34)
    row(a,ids+['单测时间',result['created_at']],height=32)
if (root/'incomplete_base256k_p').exists():
    row(a,['256K','P','原配置','未完成','并发 7 预热时报 VMFault。并发 1 至 6 完成 960 条，未生成完整结果，未用于选档。'],height=40)
cv.pairs(sheet,row,groups,identifiers,num,dec,pc,hit)
cv.history(root,sheet,row,num,dec,pc)
calibrations=sorted(root.glob('trial_?map*_*_?/evidence.json'))
if calibrations:
    from placement_report import audit
    from openpyxl.formatting.rule import DataBarRule
    routing=sheet('EPLB 路由','Flash 离线 EPLB  |  按层核对 16 卡专家分配，无冗余副本',
        '每层 512 个专家，每卡 32 个。峰均比为同一层最忙卡的路由数除以 16 卡平均路由数。预测值由采样集重新分配后计算，不包含通信、计算和映射耗时。实测性能看「同档对照」。',
        '分桶|角色|MoE 层|原最忙卡|有效 token|原峰均比|预估峰均比|跨卡移动专家|原最多路由|预估最多路由|预计峰值降幅',
        [10,9,11,13,16,18,18,17,16,18,20],[None,None,num,num,num,dec,dec,num,num,num,pc])
    seen_maps=set()
    for evidence in calibrations:
        folder=evidence.parent
        _,tag,bucket,role=folder.name.split('_')
        assert tag in (role+'map','pmapencode')
        plan=audit(folder,role,bucket)
        key=(bucket,role,plan['sha256'])
        if key in seen_maps:
            continue
        seen_maps.add(key)
        for layer in json.loads((folder/'placement.summary.json').read_text())['layers']:
            old=layer['identity_rank_load']
            new=layer['proposed_rank_load_estimate']
            row(routing,[bucket.upper(),role.upper(),layer['layer'],old.index(max(old)),
                         plan['routed_tokens_per_layer'],layer['identity_max_over_mean'],
                         layer['proposed_max_over_mean_estimate'],layer['moved_experts'],
                         max(old),max(new),1-max(new)/max(old)])
    routing.conditional_formatting.add(f'F5:F{routing.max_row}',
        DataBarRule(start_type='num',start_value=1,end_type='max',color='FABD76',showValue=True))
if any(root.glob('*/scope.csv')):
    window=sheet('P 连续窗口','单 P  |  并发 8 的独立 torch.profiler 采样，包含批次间隔',
        '每卡从第一个完整步骤开始计到最后一个完整步骤结束，合并所有流后按 16 卡累计时长计算。空闲为未记录设备活动的区间。通信及融合算子可包含同步等待。多流重叠单列。只用于定位，不代表完整压测。',
        '分桶|试验|窗口 ms|批内空闲|批间空闲|MegaMoE|AllGather|其他 RCCL|MLA|MQA|其他 GEMM|I8 GEMM|其余|多流重叠',
        [10,29,15,14,14,14,14,14,13,13,15,14,13,13],[None,None,dec]+[pc]*11)
    for path in sorted(root.glob('*/scope.csv')):
        keys=['within_idle','between_idle','MegaMoE','AllGather','other_RCCL','MLA','MQA',
              'GEMM other','GEMM I8','others','overlap']
        with path.open() as stream:
            records={x['item']:x for x in csv.DictReader(stream)}
        shares=[float(records[k]['share']) for k in keys]
        assert abs(sum(shares)-1)<1e-5
        bucket,role,tag=identifiers[path.parent.name]
        row(window,[bucket,tag,float(records['span']['mean_ms'])]+shares)
if any(root.glob('*/extended.json')):
    import extra_report
    extra_report.add(root,identifiers,sheet,row,num,dec,pc,hit)
for ws in book:
    ws.auto_filter.ref=f'A4:{col(ws.max_column)}{ws.max_row}'
    ws.sheet_properties.tabColor='25817F' if ws==s else '45709C'
out=root.with_suffix('.xlsx')
book.save(out)
verify=load_workbook(out,read_only=True)
assert verify.sheetnames==book.sheetnames
print('Verified',out.name,[(ws.title,ws.max_row-4) for ws in verify])
with zipfile.ZipFile(root.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED,compresslevel=4) as archive:
    archive.write(out,out.name)
    archive.write(Path(__file__).with_name('prior_internal.csv'),'history/prior_internal.csv')
    for item in root.glob('*/*'):
        if item.is_file() and not item.is_symlink() and item.suffix in {'.json','.csv','.gz','.md'}:
            archive.write(item,str(item.relative_to(root)))
with zipfile.ZipFile(root.with_suffix('.zip')) as archive:
    assert archive.testzip() is None
