from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
CHOICES=tuple(range(1,97))+(102,108,114,120,126,128)
COMMON=tuple(m for m in CHOICES if m<=16 or m<=96 and m%6==0)
TAIL=tuple(m for m in CHOICES if m not in COMMON)
def sizes(text):
    if text in ("common","tail","all"):return {'common':COMMON,'tail':TAIL,'all':COMMON+TAIL}[text]
    rows=tuple(map(int,text.split(',')))
    assert rows and len(set(rows))==len(rows) and set(rows)<=set(CHOICES)
    return rows
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def static_hash():
    root=Path('/opt/dtk/lib')
    files=[ROOT/p for p in ('roc.so','lt.so','bind76.py','probe.py')]
    files+=[root/'librocblas.so.5',root/'libhipblaslt.so.0']
    for ext in ('.dat','.co','.hsaco'):
        files+=sorted((root/'rocblas/library_gpu6').glob('TensileLibrary_Type_BS_HPA_Contraction_l_A*lk_Bljk_Cijk_Dijk*'+ext))
        files+=sorted((root/'rocblas/library_gpu6').glob('TensileLibrary_Type_BS_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk*'+ext))
    files+=sorted((root/'hipblaslt/library_gfx938').glob('TensileLibrary_gfx938.dat'))
    return {str(p.relative_to(ROOT) if p.parent==ROOT else p):sha(p) for p in files}
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def hardware():
    import torch
    props=torch.cuda.get_device_properties(torch.cuda.current_device())
    return {'torch':str(torch.__version__),'hip':str(torch.version.hip),'name':props.name,'cu':props.multi_processor_count,'arch':str(getattr(props,'gcnArchName',''))}
