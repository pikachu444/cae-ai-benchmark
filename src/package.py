from pc_link import *
import io,zipfile
def package(dest,custom=None,training=None):
 training=training or V/'src/fit.py'
 dest.mkdir(exist_ok=False,parents=True)
 root=COMP/'work/src632/src'
 files=[f for f in sorted((root/'crashbench').rglob("*.py")) if f.relative_to(root).parts[1] in ('__init__.py','data','models','train')]
 plan=custom or rd(V/'conf/fit.json');plan.update(commit=commit(),fit_sha=sha(training),library={str(f.relative_to(root)):sha(f)for f in files})
 dump(dest/'plan.json',plan)
 with zipfile.ZipFile(dest/'code.zip','x',compression=8)as z:
  for f in files:z.write(f,str(f.relative_to(root)))
  for f in [V/'conf/index.csv',dest/'plan.json']:z.write(f,f.name)
  z.write(training,'fit.py')
 return sha(dest/'code.zip')
if __name__=='__main__':
 run=V/'run'/sys.argv[1]
 code=package(run)
 print(code,deliver(run.name,{'code.zip':run/'code.zip'}))
 print(pc('p=v/'+repr(run.name)+'\n'+r"""
import zipfile,csv
with zipfile.ZipFile(p/'code.zip') as z:z.extractall(p/'code')
os.chdir(p/'code');sys.path.insert(0,os.getcwd())
import fit,torch
torch.set_num_threads(1)
c=get(P('plan.json'))
assert sha(P('index.csv'))==c['split_sha'] and sha(P('fit.py'))==c['fit_sha']
print(torch.__version__,torch.cuda.get_device_name(),torch.cuda.mem_get_info(),flush=True)
for e,n in [('E04','crashtral_s'),('E08','crashtral_m')]:
 ds=fit.CrashDataset(P('index.csv'),'train',[e],data_root=d/'data',limit=3,seed=1);ds.cache_ram=True
 st=fit.FieldStats.fit(ds)
 torch.manual_seed(0);m=fit.prepare(n,st,c)
 xs=[fit.feats(ds,i%3,1+i) for i in range(4)]
 ps=fit.predict(m,xs,st.to('cuda'))
 loss=sum((x['displacement']**2).mean()for x in ps)
 loss.backward()
 assert torch.isfinite(loss)
 print(e,n,float(loss.detach()),torch.cuda.max_memory_allocated(),len(ds))
 print(fit.assess(m,ds,st.to('cuda'),c)['mean_mm'])
 del m,ps,xs,loss
""",300))
 dump(run/'smoke.json',dict(code=code,at=now(),commit=commit(),config_sha=sha(run/'plan.json')))

