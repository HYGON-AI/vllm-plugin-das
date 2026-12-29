"""Compile head-major CTA output stores. Only the C entry and output strides change."""
from pathlib import Path
import subprocess,hashlib,argparse
from build import FLAGS, SYMBOL, digest, check_flash, sources, BASE_REL

def change(s,a,b):
    if s.count(a)!=1: raise ValueError(a)
    return s.replace(a,b)
def render(s,h):
    s=change(s,SYMBOL[h]+'(',SYMBOL[h]+'_headmajor(')
    if h==64:
        s=change(s,'int index_stride,','int index_stride, int out_stride,')
        s=change(s,'kv_rows <= 0)','kv_rows <= 0 || out_stride < rows*512)')
        s=change(s,'p.o_row_stride=heads*512;', 'p.o_row_stride=512;')
    else:
        s=change(s,'out_stride < heads*512','out_stride < rows*512')
        s=change(s,'p.o_row_stride=out_stride;','p.o_row_stride=512;')
    s=change(s,' rows <= 0 ||',' rows <= 0 || rows > 10240 || out_stride > 10240*512 || out_stride % 512 != 0 ||')
    return change(s,'p.o_head_stride=512;', 'p.o_head_stride=out_stride;')


PINS = {32:"c7497f4aa5fa75e4c69c4a4df07f943e344b663c9289d27633fd70825bca9e82",
        64:"14c2afaf9d8a629895444b2924b9655c84e749007e8f00e7a2e3695fdea6d1f6"}
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--base",type=Path,default=BASE_REL)
    parser.add_argument("--flashmla",type=Path,help="Compile using this reviewed tree")
    parser.add_argument("--aicc",default="aicc")
    args=parser.parse_args()
    inputs=sources(args.base)
    inc=check_flash(args.flashmla.resolve()) if args.flashmla else None
    args.out.mkdir()
    for h,name in ((64,"swa_hot"),(32,"dsa_hot")):
        header,original=inputs[name]
        code=render(original,h)
        dst=(args.out/f"h{h}").resolve()
        dst.mkdir()
        (dst/"candidate.h").write_text(header)
        native=dst/"native.hip"
        native.write_text(code)
        if digest(native)!=PINS[h]:raise ValueError(f"H{h} native source drift")
        if inc:
            lib=dst/"pitch_mla.so"
            cuid=digest(native)[:16]
            with open(dst/"build.log","w") as log:
                subprocess.run([args.aicc,"-cuid="+cuid,*FLAGS,"-I"+str(inc),str(native),"-o",str(lib)],
                               cwd=dst,check=True,stdout=log,stderr=subprocess.STDOUT)
            print(h,digest(lib),flush=True)
