"""Freeze the actual CLI parameters from a no-inference check on the reserved host."""
import json, os, subprocess, re
from pathlib import Path
import sys
n=Path('/model_copy/chenhw5_hy4_night_20261216')
assert Path.cwd()==n and os.uname().nodename.split('.')[0]=='pod2c2'
for role in 'pd':
    src=n/('checks/kit.'+role+'.'+sys.argv[1])
    cc=src/'cc'
    if role=='d': src=src/'cli_check'
    args=json.loads((src/'cli_checks'/(role+'16')/'checked_argv.json').read_text())
    args=[a.replace(str(cc),'@CC@').replace(str(src),'@INSTANCE@').replace('/cli_checks/','/services/') for a in args]
    (n/('checked_'+role+'.json')).write_text(json.dumps(args,indent=2)+'\n')
c='chenhw5_hy4_flash_d_20261213'
def cmd(*args):return subprocess.check_output(args,text=True,timeout=45).strip()
image=cmd('docker','inspect','-f','{{.Image}}',c)
version=cmd('docker','exec',c,'python3','-c','import importlib.metadata as m; print(m.version("vllm"))')
ram=int(re.search(r'MemTotal:\s*(\d+)',Path('/proc/meminfo').read_text())[1])/1024**2
cpu=re.search('model name.*?: (.*)',Path('/proc/cpuinfo').read_text())[1]
host=dict(gpu_model='Hygon gfx938 BW1301_LC 64 CU',gpu_count=16,gpu_mem_gib=154602045440/2**30,
    driver=Path('/sys/module/hycu/version').read_text().strip(),cpu_model=cpu,cpu_cores=os.cpu_count(),
    ram_gib=round(ram,1),cuda='DTK 2610')
(n/'hardware.json').write_text(json.dumps(dict(host=host,image=image,server=version),indent=2)+'\n')
