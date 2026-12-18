"""Make a P16 evidence workbook from comm_view.py and communications.py outputs."""
import sys
from pathlib import Path
from statistics import mean
from collections import Counter
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font, PatternFill,Alignment
from openpyxl.utils import get_column_letter
from comm_view import read
from kv_exchange import collect

NAMES={'vs_947a_256k':'256K · 947a','fix_p4map_256k':'256K · p4map','fix_p4cmap_1m':'1M · p4cmap'}
SITES={'KV latent':'MLA 压缩 KV','K RoPE':'MLA 旋转位置键','Index keys':'IndexPool 键','Index positions':'IndexPool 位置','Hidden':'最终隐藏状态','Engram ID':'Engram ID','Engram rows':'Engram 表行'}


def total(rows,k):
    return sum(float(x[k]) for x in rows)


def sheet(wb,name,widths,title,sub,headers,data):
    ws=wb.create_sheet(name)
    ws.sheet_view.showGridLines=False
    ws.freeze_panes='C5'
    for i,v in enumerate(widths,1):
        ws.column_dimensions[get_column_letter(i)].width=v
    def style(cell,bg,fg='132F46',bold=False,size=11):
        cell.font=Font(name='Microsoft YaHei',size=size,bold=bold,color=fg)
        cell.fill=PatternFill('solid',fgColor=bg)
        cell.alignment=Alignment(horizontal='left' if isinstance(cell.value,str) else 'right',vertical='center',wrap_text=True,indent=1)
    for idx,text in enumerate([title,sub],1):
        ws.merge_cells(start_row=idx,start_column=1,end_row=idx,end_column=len(widths))
        style(ws.cell(idx,1,text),'122E49' if idx==1 else 'E6F2F4','FFFFFF' if idx==1 else '16586D',idx==1,15 if idx==1 else 11)
        ws.row_dimensions[idx].height=36 if idx==1 else 47
    ws.row_dimensions[3].height=7
    ws.row_dimensions[4].height=43
    for j,v in enumerate(headers,1):
        style(ws.cell(4,j,v),'136B78','FFFFFF',True)
    for i,row in enumerate(data,5):
        assert len(row)==len(widths)==len(headers)
        focus=(name=='各卡明细' and row[0] in (0,5,10)) or (name=='三组对照' and i==7)
        ws.row_dimensions[i].height=64 if name=='阅读说明' else 29
        for j,v in enumerate(row,1):
            cell=ws.cell(i,j,v)
            style(cell,'FCE9CA' if focus else ('EFF6FA' if i%2==0 else 'FFFFFF'),bold=j==1)
            if isinstance(v,float):
                cell.number_format='0.00%' if '占比' in headers[j-1] or '变化' in headers[j-1] else '#,##0.000'
    if name!='阅读说明':
        ws.auto_filter.ref=f'A4:{get_column_letter(len(headers))}{len(data)+4}'
    ws.sheet_properties.pageSetUpPr.fitToPage=True
    ws.page_setup.orientation='landscape'
    ws.page_setup.fitToWidth=1
    ws.page_setup.fitToHeight=0
    return ws


def main(archive,views,out):
    wb=Workbook()
    wb.remove(wb.active)
    steps=[]
    for path,label in NAMES.items():
        raw=read(archive/path/'comm/aligned.csv')
        rr=read(views/path/'ranks.csv')
        assert len(raw)==555 and len(rr)==80
        for s in range(5):
            a=[x for x in raw if int(x['step'])==s]
            rows=[x for x in rr if int(x['step'])==s]
            assert len(a)==111 and len(rows)==16
            assert abs(total(rows,'rccl_ms')/16-total(a,'mean_ms'))<0.001
            assert abs(total(rows,'before_last_ms')/16-total(a,'pre_api_ms'))<0.001
            if path=='vs_947a_256k' and s==2:
                example,rankdata=a,rows
            late,n=Counter(int(x['last_host']) for x in a).most_common(1)[0]
            times=[float(x['first_api_ms']) for x in rows]
            steps.append([label,s,a[0]['context'].split('(')[1].split(')')[0],int(a[0]['rows']),
                          total(a,'rank0_ms'),total(a,'mean_ms'),total(a,'pre_api_ms'),
                          total(a,'pre_api_ms')/total(a,'mean_ms'),max(times)-min(times),late,n])
    table=[]
    for key,name in SITES.items():
        a=[x for x in example if x['site']==key]
        table.append([name,'AllToAll' if key.startswith('Engram') else 'AllGather',len(a),
                      int(a[0]['input_bytes']),total(a,'rank0_ms'),total(a,'rank0_pre_api_ms'),
                      total(a,'rank0_pre_api_ms')/total(a,'rank0_ms'),total(a,'mean_ms')])
    assert sum(x[2] for x in table)==111 and abs(sum(x[4] for x in table)-235.822)<0.001
    sheet(wb,'通信拆解',[25,19,13,21,18,21,17,19],
        'HY4-Flash   /   256K 单 P  ·  rank 0 的 235.822 ms 花在哪里',
        '样本 947a，step 2，4744 tokens。109 次 AllGather 和 2 次 AllToAll 一一对应 111 个设备内核。设备事件与外层通信标签只计一次。所有时长均为毫秒。',
        ['调用位置','类型','次数','单次本卡输入\n字节','rank 0 累计','末卡发起前\nrank 0 累计','发起前占比','16 卡均值'],table)
    base=min(float(x['step_start_ms']) for x in rankdata)
    detail=[[int(r['rank']),int(r['host_last_count']),float(r['rccl_ms']),float(r['before_last_ms']),
             float(r['step_start_ms'])-base,float(r['entry_to_first_ms']),float(r['first_api_ms'])-base,
             float(r['max_hip_gap_ms']),float(r['cpu_wait_ms']),r['host_cpus']] for r in rankdata]
    sheet(wb,'各卡明细',[11,16,17,19,16,19,18,19,17,15],
        '同一步  ·  rank 5 与 10 在 111 次通信中有 110 次最晚调用 HIP',
        '各卡共用最早的步骤开始时刻为零点。末卡发起前指本卡通信内核与最后一张卡进入对应 HIP 调用之前的重叠时间。该值包含部分通信工作，无法直接折算为可节省时间。',
        ['rank','最后发起\n次数','通信累计','末卡发起前\n累计','进入本步','进入至首次\n通信调用','首次调用\n时刻','首次调用前\n最大 HIP 间隔','调度等待\n采样差值','采样 CPU'],detail)
    sheet(wb,'三组对照',[23,10,14,12,15,16,20,15,19,13,14],
        '三组各五步  ·  最晚发起的卡随负载变化',
        '表中 step 从 0 起算。批次内容、代码版本和采样条件可能不同。这些数据用于定位通信，不据此推算版本收益。按每个 rank 的 111 个设备事件累计后取 16 卡均值。',
        ['样本','step','上下文\ntokens','本卡行数','rank 0\n累计','16 卡均值','末卡发起前\n16 卡均值','发起前占比','首个 HIP 调用\n跨卡极差','最常末发\nrank','末发次数'],steps)
    details=[[int(x['idx']),SITES[x['site']],int(x['group']),int(x['seq']),int(x['last_host']),int(x['last_gpu']),
              float(x['api_spread_ms']),float(x['rank0_ms']),float(x['rank0_pre_api_ms']),float(x['mean_ms'])] for x in example]
    sheet(wb,'逐次通信',[11,25,12,14,18,16,18,17,18,16],
        '4744 tokens  ·  对齐 111 次通信',
        '按事件顺序、进程组、序列号、类型和数据量核对。最晚进入 HIP 的 rank 与最晚启动设备内核的 rank 可以不同。组号仅适用于本次采集。',
        ['序号','位置','组号','Seq','HIP 最晚\nrank','GPU 最晚\nrank','HIP 跨卡\n极差','rank 0\n耗时','rank 0 末卡\n发起前','16 卡均值'],details)
    kv=collect(archive/'kv16_check_1797536620374698652')
    sheet(wb,'KV 微测',[17,23,23,20,40],
        '打包 KV 与位置键  ·  保留按行数选择的余地',
        '历史独立微测，16 卡 × 13 档共 208 次字节一致性检查。每次取 16 卡中的最大耗时，再取 5 次的中位数。表中列出 296 行及以上。负数代表更快，尚未证明端到端收益。',
        ['本卡行数','原流程 ms','打包后 ms','耗时变化','本档观察'],
        [[int(k),v['original'],v['packed'],v['packed']/v['original']-1,
          '打包后耗时下降' if v['packed']<v['original'] else '原流程耗时更短'] for k,v in kv['max_rank_median_ms'].items()])
    sheet(wb,'阅读说明',[25,53,74],'证据与限制  ·  版本 2026-12-18',
        '离线解析已保存的 Torch Profiler 记录。GPU 时间与主机提交时间按文件内公共时间基准对齐，未对各卡单独平移。原始文件摘要在压缩包中。',
        ['问题','证据','判断与下一步'],[
        ['通信实现','c10d::_allgather_base_ / c10d::alltoall_base_ 与 HIP correlation 对应 ncclDevKernel_Generic_4。','与 HCU 上 PyTorch 的 RCCL 路径一致。单靠这个符号无法确定历史进程所加载的动态库版本，或判断替换 AITER 的收益。'],
        ['AllGather','42 层各两次 MLA KV，12 层各两次索引键与位置，最后一次聚合隐藏状态。','对照 core033 的 mla_attention.py、pcp.py、pcp_manager.py 和插件 compressed_indexer.py。按消息维度和调用点交叉核实。'],
        ['AllToAll','engram_ep16.py 第 89、97 行。发送 ID，返回查表向量。','rank 0 第一笔 1.125 MiB 用时 35.606 ms，第二笔 54 MiB 用时 1.192 ms。先排查各卡到达时间差。'],
        ['主机差异','rank 5 比 rank 0 进入该步晚约 8.36 ms，步内到首通信又多用约 27.19 ms。','CPU 调度等待取宿主机同名 worker 在窗口内首尾样本的差值。主机提交间隔仍可包含 Python、运行库、等待和采集开销。需用低干扰计时复核。'],
        ['Perfetto','RCCL 文件显示五步和 16 个 rank。GPU_and_HIP 文件按卡保留选中一步的设备流、拷贝及 HIP 通信调用。','压缩 JSON 可直接加载。少量有时间交叠的原始事件单列在 overlap 轨道。未改变事件持续时间，未把标签重复计入。']])
    wb.save(out)
    assert len(load_workbook(out,read_only=True).sheetnames)==6


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
