"""Build a separate, IPC-only 4-wave qualification for the 65,536-token P budget.

Leave the scripts associated with the 3,072-row evidence byte-for-byte intact.
Only the capacity and the extra shape coverage differ; no alternate launches.
"""
import hashlib
from pathlib import Path
import sys

SRC=Path(__file__).resolve().parent
EXPECTED={
    'run_once.py':'33e9ae1a4d919de792d8f399c5cf2e725308dbff7120af6ba4d2d42341b5b005',
    'probe.py':'ce625c21953ad14a09fe2a36054216008cc6966144ef19941a89dbea8ab4112c',
    'flash_ref.py':'01e08c7f1613d88f6234a434bd1ef1f77a9817a06eb0be306efe95be7bb075ee',
    'tile64.py':'d7356b88e65228511edae35f0ee9b9df9f5db41a2901936c1c4360d43f76601f',
    'verify.py':'e6621d84c72c3f2835e192af2785fc0bf8d646cf747e9e59f3528c4b10977c2b'
}


def build(folder):
    if folder.name!='mls4wide' or folder.exists() or folder.is_symlink():
        raise ValueError('create a separate, new mls4wide')
    files={}
    for file,pin in EXPECTED.items():
        raw=(SRC/file).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=pin:
            raise ValueError('probe changed: '+file)
        files[file]=raw.decode()
    def change(file, key, new):
        if files[file].count(key)!=1:
            raise ValueError(key)
        files[file]=files[file].replace(key,new)
    src=files['run_once.py']
    a=src.index('    if SRC.name==')
    b=src.index('    sys.path.insert',a)
    files['run_once.py']=src[:a]+'''    if (SRC.name!="mls4wide" or args.transport!="ipc" or args.capacity!=4608
            or args.case not in ("layout","int8_4w")):
        p.error("only 4608-row IPC 4-wave INT8 after a separate layout check")
'''+src[b:]
    change('run_once.py','if SRC.name=="mls4w":','if SRC.name=="mls4wide":')
    change('probe.py','(3072,"4","0"), "bf16_256": (256,"4","1")','(4608,"4","0")')
    change('probe.py','list(TRACE_ROWS) if case=="int8_4w"', 'list(TRACE_ROWS)+[3072,3328,4096,4098] if case=="int8_4w"')
    change('probe.py','    events(args.capacity,args.case,0)',
           '''    require(args.case in ("layout","int8_4w") and args.capacity==4608 and args.transport=="ipc",
            "no generic kernel or implicit selection")
    events(args.capacity,args.case,0)''')
    change('tile64.py','{"tile64":64,"bf16_256":256,"int8_4w":3072}', '{"int8_4w":4608}')
    for name in ('verify.py','tile64.py'):
        change(name,'64,296,1218,2074,2562','64,296,1218,2074,2562,3328,4098,4608')
    folder.mkdir(mode=0o700)
    for name,body in files.items():
        compile(body,name,'exec')
        (folder/name).write_text(body)


if __name__=='__main__':
    build(Path(sys.argv[1]))
