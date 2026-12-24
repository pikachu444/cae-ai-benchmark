from package import *
from itertools import chain
ev=files(R)+list(T.glob('*.py'))+[T/'env.sh',T/'README.md']+files(T/'work/src632')+[T/'work/src.tar']
ev+=list((T/'kaggle_static01').glob('*.py'))+[T/'kaggle_static01/build/runner.py',T/'kaggle_static01/receipt.json',T/'kaggle_static01/plan.json']
ev+=[C/'data_v1/raw/index.csv', C/'data_v1/raw/manifest.json',H/'docs/DESIGN_ko.md']
ev+=[C/'kaggle/state'/f'receipt_r{i}.json' for i in range(15,19)]
ev+=[C/'kaggle/state/round18'/x for x in ('plan.json','allocation.json','STATUS.md','events.json','dispatch.log','reporting.log')]
ev+=[C/'kaggle/build'/f'crashtral-spec-r{i}'/'runner.py' for i in range(15,19)]
ev+=list((C/'kaggle').glob('watch_checks.py'))
cb=C/'crashbench'
ev+=[cb/x for x in subprocess.check_output(['git','-C',str(cb),'ls-files'],text=True).splitlines() if not x.startswith('.github/')]
ev+=list(chain.from_iterable(files(H/d) for d in ('src','tests','examples','tools')))+[H/'pyproject.toml',H/'README.md']
ev+=[W/q for q in ('common_assembly_early.py','impact_assembly_5ba98e0.cpp','assembly.so','assembly_quartic.so','shell_e04.so')]
ev+=files(W/'finite_plate')
ev+=list((C/'comparison/work/laptop').glob('*/*.json'))
ev+=[T/'work/laptop'/d.name/'model.pt' for d in []]
allowed=[p for p in ev if p.is_file() and p.suffix not in ('.pyc','.pyo','.so','.tar','.png') and '.git' not in p.parts]
for p in allowed:
 b=p.read_bytes()
 if re.search(rb'BEGIN (?:RSA |OPENSSH )?PRIVATE KEY|ghp_[a-zA-Z0-9]{32,}|ya29\.[A-Za-z0-9_-]{25,}|(?:api_key|password|access_token|refresh_token)\s*["\x27]?\s*[:=]\s*["\x27][a-zA-Z0-9_-]{16,}',b,re.I):raise RuntimeError(str(p))
assert len([p for p in ev if p.name=='runner.py'])>=5
for ref in re.findall(r'\]\(([^)]+)\)',(R/'CAE_comparison.md').read_text()):
 target=(R/ref).resolve()
 assert any(p.resolve()==target or target in p.resolve().parents for p in ev if p.is_file()),ref
a=pack('02_Code_reports_evidence.zip',ev,compress=True)
fs=files(W/'common_impact')+files(W/'common_static')+[W/'opencourant_test_inputs.zip']
expected={W/'opencourant_test_inputs.zip':'0d79203bc287681a5196e542ad02ad255bbcc5dd3bb575b6c5fa2fd2a0aee69d'}
for p in R.glob("chidenn_*.csv"):
 for r in read(p):
  expected[W/('common_static' if len(r['example'])==2 else 'common_impact')/(r['run_id']+'.npz')]=r['sha256']
assert len(expected)==199 and set(expected)<=set(fs)
b=pack('06_CHiDeNN_results.zip',fs,expected)
c=pack('04_Static_data.zip',[C/'hidenn/ds/hidenn_e8_e9.cbtar']+[p for p in (H/'results').glob('e*') if p.name.startswith(('e8_chip_warpage','e9_housing'))],{C/'hidenn/ds/hidenn_e8_e9.cbtar':j(R/'static_evidence.json')['archive_sha256']})
for p in [b,c]:upload(p)
