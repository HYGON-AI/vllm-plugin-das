"""Single-P comparison for review. No raw prompts or request IDs are copied."""
from pathlib import Path
import hashlib
import json
import sys

from openpyxl import Workbook,load_workbook
from openpyxl.styles import Alignment,Font,PatternFill
from openpyxl.utils import get_column_letter
from compare_profiles import read


def book_for(records, source):
    book=Workbook()
    book.remove(book.active)

    def sheet(name,title,subtitle,cols,widths,rows,formats=(),tall=25):
        ws=book.create_sheet(name)
        ws.sheet_view.showGridLines=False
        ws.sheet_view.zoomScale=85
        ws.freeze_panes='C5'
        def put(i,j,value,bg,fg,bold=False,sz=10):
            cell=ws.cell(i,j,value)
            cell.fill=PatternFill('solid',fgColor=bg)
            cell.font=Font(name='Microsoft YaHei',size=sz,bold=bold,color=fg)
            cell.alignment=Alignment(horizontal='left' if isinstance(value,str) else 'right',
                                     indent=1,vertical='center',wrap_text=isinstance(value,str))
            return cell
        for i,v in enumerate([title,subtitle],1):
            ws.merge_cells(start_row=i,end_row=i,start_column=1,end_column=len(cols))
            ws.row_dimensions[i].height=(37,53)[i-1]
            put(i,1,v,('163154','E6EDF7')[i-1],('FFFFFF','163154')[i-1],i==1,15 if i==1 else 10)
        ws.row_dimensions[3].height=6
        ws.row_dimensions[4].height=31
        for c,(key,w) in enumerate(zip(cols,widths),1):
            ws.column_dimensions[get_column_letter(c)].width=w
            put(4,c,key,'215F6E','FFFFFF',True)
        for r,line in enumerate(rows,5):
            ws.row_dimensions[r].height=tall
            assert len(cols)==len(line)
            for c,v in enumerate(line,1):
                shade='EDF3F7' if r%2==0 else 'FFFFFF'
                cell=put(r,c,v,shade,'173450',c==1)
                if formats and formats[c-1]:
                    cell.number_format=formats[c-1]
        ws.auto_filter.ref='A4:'+get_column_letter(len(cols))+str(ws.max_row)
        ws.sheet_properties.pageSetUpPr.fitToPage=True
        ws.page_setup.orientation='landscape'
        ws.page_setup.fitToWidth=1
        ws.page_setup.fitToHeight=1

    cols=['单 P 模型和桶','并发','实际 RPS','TTFT ms','命中率','输入/请求','未命中/请求','输入 TPM/卡','输入目标','达成率','未命中 TPM/卡','未命中目标','达成率']
    widths=[21,9,12,15,13,15,16,17,16,12,18,16,12]
    formats=[None,'0','0.0000','#,##0.00','0.00%','#,##0.0','#,##0.0','#,##0','#,##0','0.0%','#,##0','#,##0','0.0%']
    note='16 卡单 P，PCP16、EP16、MegaMoE，输出 1 token。不同模型各用自己的客户负载和门槛。数值为内部观察，均未通过全部自检，禁止作为正式验收结果。'
    summary=[r for r in records if r[1]==8]
    sheet('并发8','同为并发 8，吞吐和目标达成率要分开看',note,cols,widths,summary,formats,33)
    sheet('逐并发','单 P 并发 1 到 8 的两轮均值',note,cols,widths,sorted(records,key=lambda row:row[1]),formats)
    rows=[
        ['共同设置','PCP16、EP16、TP1','PCP16、EP16、TP1','单台 16 卡。max_num_batched_tokens 均为 40,960。均禁用异步调度。'],
        ['MoE 与注意力','MegaMoE、FlashMLA Sparse','MegaMoE、FlashMLA Sparse','后端名称相同。模型结构、专家数量及量化缓存配置不同。'],
        ['单 P 调度','HYV4PCPProducerScheduler','沿用 Flash 调度路径','正式版单 token 诊断替代了 8-token 探针。Flash 保留客户工具原探针。'],
        ['专家部署','静态 R16，已核实融合映射生效','原始 512 个专家槽位','正式版路由表对应 77 层、256 个逻辑专家。Flash 需独立校准 41 层、512 个逻辑专家。'],
        ['iHC','原生 iHC，启动参数 4/4','gfx938 两阶段按负载调优','正式版日志能确认 iHC 和 R16 映射融合生效，不能从单轮结果拆出各自贡献。'],
        ['图和分词','强制 eager，renderer workers 为 4','分段图，长输入并行分词，首条与原 ID 对照','先对照同一模型、同一并发，再比较单变量收益。'],
        ['启动配置','最大长度 135,168，KV auto','最大长度 327,680，KV fp8_ds_mla','最大长度不代表本轮输入长度，实际平均值见逐并发表。'],
        ['计分客户端','vLLM 0.33，hy4-official','vLLM 0.24，hy4-flash-256k 与 hy4-flash-1m','每个并发各测两轮，每轮预热 10 条、正式 80 条。未混入正式版直接送 token ID 的补测。'],
        ['解读','输入目标 150 万','输入目标 910 万和 530 万','同一指标的达成率分母不同。命中部分也计入总输入 TPM，未命中只计算需要新增处理的部分。'],
    ]
    sheet('配置核对','已核实的服务差异','正式版来自 126 的启动脚本和当轮日志。Flash 来自 127 对应试验。单组实测不能证明某个开关贡献了多少。',['项目','Hy4 正式版','Hy4-Flash','说明'],[20,35,38,59],rows,tall=55)
    sheet('数据来源','汇总来源和可追溯信息','数据按客户工具逐档 QPM ÷ 60 计算 RPS，TPM 除以实际使用卡数。保留结果文件校验，便于复核。',['模型和桶','位置','result.json SHA256','失败和跳过的自检'],[22,48,55,33],source,tall=64)
    return book


def main(output, paths):
    profiles=[('hy4-official','Hy4 正式版',1500000,77000),('hy4-flash-256k','Flash 256K',9100000,410000),
              ('hy4-flash-1m','Flash 1M',5300000,300000)]
    assert len(paths)==3
    records=[]
    source=[]
    for f,(profile,label,base,miss) in zip(paths,profiles):
        j=json.loads(f.read_text())
        if j['profile']!=profile or j['submission_grade']:
            raise ValueError('review scope or eligibility note')
        source.append([label,'/'.join(f.parts[-4:]),hashlib.sha256(f.read_bytes()).hexdigest(),
                       ', '.join(k['id']+' '+k['status'] for k in j['checks'] if k['status']!='PASS')])
        values=list(read(f,16))
        assert sorted(v['concurrency'] for v in values)==list(range(1,9))
        for v in values:
            left=v['input_tpm_per_card']
            right=v['uncached_tpm_per_card']
            records.append([label,v['concurrency'],v['rps'],v['ttft_ms'],v['prefix_hit_pct']/100,
                            v['input_per_req'],v['uncached_per_req'],left,base,left/base,right,miss,right/miss])
    book=book_for(records, source)
    book.save(output)
    verify=load_workbook(output,read_only=True)
    assert verify.sheetnames==book.sheetnames and verify['逐并发'].max_row==28
    for r in records:
        if r[1]==8:
            print(r[0],r[2],r[3],r[7],r[10])


if __name__=='__main__':
    main(Path(sys.argv[1]),[Path(f) for f in sys.argv[2:]])
