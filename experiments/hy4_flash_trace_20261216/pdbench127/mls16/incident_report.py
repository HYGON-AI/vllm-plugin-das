"""Export only the diagnostic parameters and rank milestones, never device addresses."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import zipfile


def report(root, export):
    export.mkdir(parents=True, exist_ok=True)
    detail, cases = [], []
    for folder in sorted(root.glob('mls_check_*')):
        rows=[]
        for i in range(16):
            data=[json.loads(line) for line in (folder/f'rank_{i:02d}.jsonl').read_text().splitlines()]
            assert data and all(item['rank']==i for item in data)
            head=data[0]
            if head['case']!='smoke':
                break
            last=data[-1]
            cap=head['capacity']
            alloc=next(item['local_bytes'] for item in data if item['stage']=='layout' and item['capacity']==cap)
            verified=[item for item in data if item['stage']=='verified']
            assert [(x['rows'],x['fmt']) for x in verified]==[(n,fmt) for n in (3,17,63,64) for fmt in ('5d','3d')][:len(verified)]
            marks=dict(capacity=cap,rank=i,local_bytes=alloc,complete_calls=len(verified),
                       worst_checked_relative_l2=max(x['worst_relative_l2'] for x in verified),
                       last=last['stage'],epoch=last.get('epoch'),rows=last.get('rows'),fmt=last.get('fmt'))
            rows.append(marks)
        if not rows:
            continue
        assert len(rows)==16
        detail.extend(rows)
        log=(folder/'console.log').read_text(errors='replace')
        good=all(x['last']=='done' and x['complete_calls']==8 for x in rows)
        fault=all((x['last'],x['epoch'],x['rows'],x['fmt'],x['complete_calls'])==
                  ('prepare_done',2,63,'5d',4) for x in rows)
        assert good != fault
        assert (int((folder/'exit.txt').read_text())==0)==good
        assert ('HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION' in log and '0x29' in log and 'KERNEL VMFault' in log)==fault
        if fault:
            assert 'w4a8_mls_fused_kernelILi0ELi0ELi0ELi0ELb0ELb1EEE' in log
        cases.append(dict(capacity=cap,versions=head['versions'],transport=head['transport'],
                          local_bytes=alloc,checks=sum(x['complete_calls'] for x in rows),
                          worst_checked_relative_l2=max(x['worst_checked_relative_l2'] for x in rows),
                          result='pass' if good else '0x29 at 63 rows after prepare_done'))
    assert sorted(c['capacity'] for c in cases)==[64,1280,3072]
    (export/'cases.json').write_text(json.dumps(cases,indent=2)+'\n')
    with (export/'progress.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    for name in ('flash_ref.py','probe.py','verify.py'):
        directory=next(m for m in root.glob('mls_check_*') if (m/'rank_00.jsonl').read_text().splitlines()[0].find('"capacity": 1280, "case": "smoke"')>=0)
        src=directory/name
        assert hashlib.sha256(src.read_bytes()).hexdigest()==json.loads((directory/'launch.json').read_text())['hashes'][name]
        if name=='probe.py':
            # Share the actual evaluation loop without internal node addresses or paths.
            core=src.read_text()
            body=core[core.index('    target = args.output/'):core.index('def main():')]
            core=core[:core.index('ROOT = Path(')] + core[core.index('CAPACITIES = '):core.index('def run_device(args):')]
            core += '''def run_device(args):
    require(sys.version_info[:2] == (3,12) and importlib.metadata.version('deepgemm') == VERSION, "environment mismatch")
    rank=int(os.environ['LOCAL_RANK'])
    require(int(os.environ['RANK'])==rank and int(os.environ['WORLD_SIZE'])==16, "single EP16")
    ROOT=args.output
''' + body
            core += '''if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--capacity",type=int,choices=(64,1280,3072),required=True)
    args=parser.parse_args()
    args.case="smoke"
    args.transport="ipc"
    run_device(args)
'''
            compile(core,"probe.py","exec")
            (export/name).write_text(core)
        elif name=='verify.py':
            # v1 did not query the additional 1280 config on 64/3072 probes.
            code=src.read_text().replace("        for capacity in CAPACITIES:", """        caps=tuple(r["capacity"] for r in lines if r["stage"]=="layout")
        require(caps in (CAPACITIES, (64,2048,2688,3072,4608)) and cap in caps,"wrong layout list")
        if i==0:
            first_caps=caps
        require(caps==first_caps,"rank layouts differ")
        for capacity in caps:""")
            (export/name).write_text(code)
        else:
            (export/name).write_bytes(src.read_bytes())
    (export/'README.txt').write_text(Path(__file__).with_name('HANDOFF.txt').read_text())
    with zipfile.ZipFile(export.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as out:
        for name in ('README.txt','cases.json','progress.csv','probe.py','flash_ref.py','verify.py'):
            out.write(export/name,name)
    print([(c['capacity'],c['result'],c['checks']) for c in cases])

if __name__=='__main__':
    report(Path(sys.argv[1]),Path(sys.argv[2]))
