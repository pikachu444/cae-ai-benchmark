if __name__ == '__main__':
 from audit_hold import require_release
 require_release()
from context import *
from kaggle import api
from kaggle.api.kaggle_api_extended import ApiGetDatasetRequest
import shutil,base64
x=V/'run'/sys.argv[1];n=int(x.name[3:]);assert x.name==f'dyn{n:02d}' and 3<=n<=5
prev=f'dyn{n-1:02d}';config=rd(V/'conf/sweep.json');plan=rd(x/'plan.json')
dest=x/'kaggle';target=f'pikachu444/cae-p1v2-d{n:02d}-direct';dataset='pikachu444/crashtral-data-v1'
assert set(plan['archives'])==set(config['groups'][n-3])
assert plan['archives']=={e:config['sha'][e] for e in plan['archives']}
assert len(rd(V/'out'/prev/'verified_all.json'))>=6
def cli(*args):return subprocess.check_output(['kaggle',*args],timeout=180,text=True).strip()
assert not (x/'attempt.json').exists()
meta=rd(C/'kaggle/build/crashtral-spec-r18/kernel-metadata.json')
meta.update(id=target,title=target.split('/')[1],kernel_sources=[])
assert meta['is_private'] is True and meta['dataset_sources']==[dataset]and not meta['competition_sources']
assert rd(x/'check.json')['code']==sha(x/'code.zip')
assert len(list((V/'out/dyn01/kaggle').rglob('verified.json')))==2
assert 'COMPLETE' in cli('kernels','status',rd(V/'run'/prev/'accepted.json')['slug'])
assert sha(V/'src/fit.py')==rd(x/'plan.json')['fit_sha']
q=ApiGetDatasetRequest();q.owner_slug,q.dataset_slug=dataset.split('/')
with api.build_kaggle_client()as client:
 ds=client.datasets.dataset_api_client.get_dataset(q)
 assert ds.is_private is True and ds.current_version_number==17,ds.current_version_number
assert cli('datasets','status',dataset).lower()=='ready'
prior=cli('kernels','list','--mine','--page-size','100','--csv')
assert prior.startswith('ref,') and not any(k in prior for k in [target,f'cae-p1v2-d{n:02d}'])
for slug in ['crashtral-spec-r18','cae-static-e8e9-s01']:assert 'COMPLETE' in cli('kernels','status','pikachu444/'+slug)
hours=float(next(x for x in cli('quota').splitlines()if x.strip().startswith('GPU ')).split()[2].removesuffix('h'))
assert hours>=config['quota_min_h'] and shutil.disk_usage(V).free>config['free_min_gib']*2**30
dest.mkdir(exist_ok=True)
s=(V/'src/physics_kernel.py').read_text().replace('INSERT_PAYLOAD',base64.b64encode((x/'code.zip').read_bytes()).decode()).replace('INSERT_SHA',sha(x/'code.zip'))
s=s.replace('caev2d02',f'caev2d{n:02d}')
a=s.index("for e,digest in ");b=s.index(" f,=P('/kaggle/input')",a)
s=s[:a]+'for e,digest in '+repr(sorted(plan['archives'].items()))+':'+chr(10)+s[b:]
compile(s,'runner.py','exec')
if '--check-only' in sys.argv:print('validated');sys.exit(0)
(dest/'runner.py').write_text(s);dump(dest/'kernel-metadata.json',meta)
assert {f.name for f in dest.iterdir()}=={'kernel-metadata.json','runner.py'}
print(cli('kernels','push','-p',str(dest),'--dry-run') if '--dry-run' in cli('kernels','push','--help') else 'local validation',flush=True)
record(x/'push',dict(target=target,meta=meta,code=sha(dest/'runner.py'),plan=sha(x/'plan.json'),hours=hours,version=17))
with (x/'attempt.json').open('x')as f:json.dump(dict(slug=target,at=now(),private=True),f)
a=cli('kernels','push','-p',str(dest));print(a,flush=True)
assert 'successfully pushed' in a and target in a
dump(x/'accepted.json',dict(at=now(),answer=a,slug=target))
