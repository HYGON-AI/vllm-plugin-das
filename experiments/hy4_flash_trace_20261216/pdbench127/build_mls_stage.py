"""Create a P-only pinned launcher for the gfx938 W4A8 MLS wheel."""
import ast,hashlib,json,shutil,sys
from pathlib import Path
dest=Path(sys.argv[1])
assert dest.name=='mls_stage' and not dest.exists()
for k,h in json.loads(Path('kit_sources.json').read_bytes()).items():
    if k.startswith('stage/'):
        assert hashlib.sha256(Path(k).read_bytes()).hexdigest()==h
shutil.copytree('stage',dest,ignore=shutil.ignore_patterns('__pycache__','d.py','bin'))
p=dest/'p.py'
s=p.read_text().replace('FLAGS = dict(', "FLAGS = dict(DG_W4A8_MLS='1', W4A8_HANG_FIX='0', ")
s=s.replace("        args['max_model_len'] = MAXLEN", "        env.update(DG_W4A8_MLS='1', W4A8_HANG_FIX='0')\n        args['max_model_len'] = MAXLEN")
assert s.count("DG_W4A8_MLS='1'")==2
ast.parse(s)
p.write_text(s)
p=dest/'serve_role.py'
s=p.read_text().replace("'W4A8_HANG_FIX', 'W4A8_BM'", "'DG_W4A8_MLS', 'W4A8_HANG_FIX', 'W4A8_BM'")
ast.parse(s)
p.write_text(s)
print(json.dumps({str(f.relative_to(dest.parent)):hashlib.sha256(f.read_bytes()).hexdigest()
                  for f in sorted(dest.rglob('*')) if f.is_file()},indent=2))
