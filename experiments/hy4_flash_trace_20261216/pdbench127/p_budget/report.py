"""Create an internal review workbook from the archived P16 measurements."""
from pathlib import Path
import csv
import sys
from statistics import mean
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as col


def publish(source,dest):
    def read(filename):
        with (source/(filename+'.csv')).open() as f:
            return list(csv.DictReader(f))

    wb=Workbook()
    wb.remove(wb.active)
    def table(title,subtitle,heads,widths,data,formats,freeze=2):
        ws=wb.create_sheet(title)
        ws.sheet_view.showGridLines=False
        ws.sheet_view.zoomScale=90
        ws.sheet_properties.pageSetUpPr.fitToPage=True
        ws.page_setup.orientation='landscape'
        ws.page_setup.fitToWidth=1
        ws.page_setup.fitToHeight=0
        ws.freeze_panes=col(freeze+1)+'5'
        ws.print_title_rows='1:4'
        ws.sheet_properties.tabColor='14796B'
        for i,w in enumerate(widths,1):
            ws.column_dimensions[col(i)].width=w
        for n,t in enumerate(['HY4-Flash W4A8   /   '+title,subtitle],1):
            ws.merge_cells(start_row=n,end_row=n,start_column=1,end_column=len(heads))
            c=ws.cell(n,1,t)
            c.font=Font(name='Microsoft YaHei',size=15 if n==1 else 10,
                        bold=n==1,color='FFFFFF' if n==1 else '294960')
            c.fill=PatternFill('solid',fgColor='17354D' if n==1 else 'E7F3F3')
            c.alignment=Alignment(vertical='center',indent=1,wrap_text=True)
            ws.row_dimensions[n].height=34 if n==1 else 42
        ws.row_dimensions[3].height=6
        for r,vals in enumerate([heads]+data,4):
            assert len(vals)==len(heads)==len(widths)==len(formats)
            ws.row_dimensions[r].height=32 if r==4 else 25
            for j,value in enumerate(vals,1):
                c=ws.cell(r,j,value)
                color='166A6A' if r==4 else ('EDF5FA' if r%2==0 else 'F8FBFD')
                text='FFFFFF' if r==4 else '193648'
                if value in ('FAIL','WARN','PASS'):
                    color={'FAIL':'FDE5DB','WARN':'FFF3D5','PASS':'D9F2EC'}[value]
                    text={'FAIL':'9E3729','WARN':'87540D','PASS':'14634E'}[value]
                if r>4 and j>1 and heads[j-1]=='RPS 变化':
                    text='0C7760' if value>=0 else 'A53F28'
                c.alignment=Alignment(vertical='center',horizontal='center',wrap_text=True)
                c.fill=PatternFill('solid',fgColor=color)
                c.font=Font(name='Microsoft YaHei',size=10,color=text,bold=r==4 or value=='FAIL')
                if r>4 and formats[j-1]:
                    c.number_format=formats[j-1]
        ws.auto_filter.ref='A4:'+col(len(heads))+str(4+len(data))
    dec='0.000'
    pc='0.00%'
    step=read('steps')
    cost=read('routing')
    groups=read('kit_comparison')
    rows=[]
    for d in groups:
        rows.append([d['bucket'].upper(),int(d['concurrency']),float(d['before_rps']),
                     float(d['after_rps']),float(d['change']),float(d['before_ttft_ms'])/1000,
                     float(d['after_ttft_ms'])/1000,'未通过'])
    table('离线 EPLB 对照','2026-12-17  |  单 P 16 卡，旧包 g1b0abc。两轮各 80 条，P 输出 1 token。1M 启用并行分词，256K 未启用。各桶内控制条件相同。全部组客户自检 C9 失败，仅用于内部排查。',
          ['分桶','并发','关闭 RPS','开启 RPS','RPS 变化','关闭 TTFT 秒','开启 TTFT 秒','整组 C9'],
          [12,10,15,15,15,17,17,14],rows,[None,None,dec,dec,'+0.00%;-0.00%;0.00%',dec,dec,None])
    rows=[]
    for row in read('matched_calls'):
        rows.append([int(row['call'])]+[float(row[k]) for k in ('calibration_original_card_peak',
            'before_ms','after_ms','delta_ms','drop_fraction')])
    table('1M 同形状对照','按执行次序列出 41 次 MegaMoE。每项是 5 步的 16 卡共同运行区间均值，单位 ms。每步调度 40960 token，每卡 2562 行。校准比值来自独立路由计数。',
          ['调用次序','最忙卡 / 均值','关闭 ms','开启 ms','开启减关闭 ms','区间缩短'],
          [14,22,16,16,21,16],rows,[None,dec,dec,dec,dec,pc],1)
    rows=[]
    for d,s in zip(cost,step,strict=True):
        assert d['run']==s['run'] and d['step']==s['step']
        rows.append([d['run'],int(d['step']),int(d['rows']),int(s['tokens']),
                     float(d['mega_mean_ms']),float(d['topk_mean_ms']),float(d['map_mean_ms']),
                     float(s['span_ms']) if s['span_ms'] else None,int(d['overlap_gt_1us'])])
    table('采样耗时','单步 41 次的各卡累计耗时取均值。步长缺测留空。同流时间戳重叠超过 1 微秒记为异常。耗时不能直接换算成可节省时间。采样与计分分开。',
          ['历史运行名','步骤','每卡行数','调度 token','MegaMoE ms','TopK ms','映射 ms','步长 ms','时间异常数'],
          [34,8,12,14,16,13,13,14,14],rows,[None,None,None,None,dec,dec,dec,dec,None])
    rows=[]
    for d in read('stability'):
        rows.append([d['run'],int(d['c']),d['status']]+[float(d[k]) for k in
             ('client_ttft_ms_r1','client_ttft_ms_r2','mean_ttft_ms_spread','qpm_spread',
              'prefix_hit_r1','prefix_hit_r2','prefill_ms_r1','prefill_ms_r2')])
    table('C9 稳定性','分档计算两次测量的极差除以均值。TTFT 或 QPM 离散度超过 1% 提示，超过 3% 失败。客户端每轮 80 条，服务端前缀命中和 prefill 统计含预热共 90 条。单档通过不代表整次通过。',
          ['历史运行名','并发','单档判定','TTFT 1 ms','TTFT 2 ms','TTFT 波动','QPM 波动','命中率 1','命中率 2','Prefill 1 ms','Prefill 2 ms'],
          [34,9,12,14,14,15,15,14,14,16,16],rows,
          [None,None,None,'0.00','0.00',pc,pc,'0.000%','0.000%','0.00','0.00'])
    with dest.open('xb') as f:
        wb.save(f)
    check=load_workbook(dest,read_only=True)
    assert [s.max_row for s in check.worksheets]==[20,45,34,68]
    assert round(check.worksheets[0]['E9'].value*100,2)==7.97
    assert round(mean(check.worksheets[2][f'F{i}'].value for i in range(10,15)),2)==28.5
    check.close()


if __name__=='__main__':
    publish(*map(Path,sys.argv[1:]))
