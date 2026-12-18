"""Produce the cross-rank chart for the 947a diagnostic prefill."""
import csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
f=FontProperties(fname='/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family']=f.get_name()
plt.rcParams['axes.unicode_minus']=False
with open(sys.argv[1]) as h:
    rows=sorted([r for r in csv.DictReader(h) if r['step']=='2'],key=lambda x:int(x['rank']))
assert len(rows)==16 and '4744' in rows[0]['context']
fig,(a,b)=plt.subplots(1,2,figsize=(13,7.4),dpi=150,gridspec_kw={'width_ratios':[2.3,1]})
fig.subplots_adjust(left=.09,right=.965,top=.785,bottom=.16,wspace=.19)
dark='#142e44'
teal='#087c81'
orange='#d7802e'
fig.text(.055,.915,'HY4-Flash  /  256K 单 P     同一步里，最晚发起通信的卡反而计时更短',fontsize=19,color=dark,weight='bold')
fig.text(.055,.859,'样本 947a    ·    4,744 tokens    ·    16 卡 PCP16 + EP16    ·    每卡 109 次 AllGather、2 次 AllToAll',fontsize=12,color='#48667b')
for ax,title,maxx in ((a,'每卡 RCCL 内核累计时长（ms）',285),(b,'最后进入 HIP 调用的次数',80)):
    ax.set_title(title,pad=12,loc='left',fontsize=13,color=dark,weight='bold')
    ax.set_xlim(0,maxx)
    ax.set_ylim(15.7,-.7)
    ax.set_yticks(range(16),[f'Rank {i:02}' if ax==a else str(i) for i in range(16)])
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e5ebef',linewidth=.8)
    ax.tick_params(length=0,pad=5,colors=dark,labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in (5,10):
        ax.axhspan(i-.48,i+.48,color='#fff4e6',zorder=-2)
for i,r in enumerate(rows):
    ms=float(r['rccl_ms'])
    pre=float(r['before_last_ms'])
    count=int(r['host_last_count'])
    a.barh(i,pre,color=teal,height=.6)
    a.barh(i,ms-pre,left=pre,color='#9ac5ce',height=.6)
    a.text(ms+3,i,f'{ms:.1f}',va='center',color=dark,fontsize=10)
    b.barh(i,count,height=.6,color=orange if i in (5,10) else '#8cabc0')
    b.text(count+1.5,i,str(count),va='center',fontsize=10,color=dark)
fig.text(.06,.067,'■',color=teal,fontsize=16)
fig.text(.08,.07,'最后一个 rank 进入对应 HIP 调用之前',color=dark,fontsize=11)
fig.text(.38,.067,'■',color='#9ac5ce',fontsize=16)
fig.text(.4,.07,'其余内核时长',color=dark,fontsize=11)
fig.text(.55,.07,'前段也可包含通信工作，不能全算作可消除的等待。',color='#536e83',fontsize=10)
fig.savefig(sys.argv[2],facecolor='white')
