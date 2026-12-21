from pc_link import *
import traceback,tarfile
ids=['E09_%04d'%i for i in [57,61,78,82,90,93,95,99,107,114,115,139,146,149,156,157,165,167]]+['E10_0073','E10_0078']
target=V/'out/recovery'
worker=r"""
import csv,tarfile,numpy as np
sys.path[:0]=[str(s),str(d)]
import qc,to_zarr,zarr
plan=next(r for r in csv.DictReader((s/'batch_plan.csv').open(encoding='utf8'))if r['run_id']==k)
ex=plan['example'];r=s/ex/'runs'/k;out=v/'restored'/k
proof=out/'verified.json'
if not proof.exists():
 assert not out.exists(),k
 out.mkdir(parents=True,exist_ok=False)
 meta=dict(cfg=cfg,commit=subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD']).decode().strip(),converter=sha(s/'to_zarr.py'),quality=sha(s/'qc.py'),input=sha(r/(k+'.k')),vtk={p.name:sha(p)for p in sorted(r.glob('*.vtk'))})
 assert len(meta['vtk'])==get(r/'timing.json')['vtk_files']==(13 if k.startswith('E09')else 74)
 (out/'input.json').write_text(json.dumps(meta))
 q=qc.evaluate(r);assert q['passed'],q
 z=out/ex/(k+'.zarr');z.parent.mkdir()
 to_zarr.convert(r,z,split=plan['split'],tags=plan['tags'],qc=q)
 check=to_zarr.verify(r,z);g=zarr.open_group(z,mode='r')
 t=g['time'][:];assert np.all(np.diff(t)>0)
 for f in ('displacement','von_mises','plastic_strain'):
  arr=g['fields/'+f][:];assert np.isfinite(arr).all() and len(arr)==len(t)
 attr=g.attrs.asdict();params=g['params'].attrs.asdict();wall=params.pop('wall_time_s')
 for key in ['version','solver']:params.pop(key,None)
 row={**attr,**q,'plan_split':plan['split'],'split':plan['split'],'params':json.dumps(params,sort_keys=True),'wall_time_s':wall}
 (z/'.verified').write_text(json.dumps(check))
 archive=out/(k+'.tar')
 with tarfile.open(archive,'x')as tf:tf.add(z,arcname=ex+'/'+z.name)
 proof.write_text(json.dumps(dict(row=row,proof=check,inputs=meta,archive_sha=sha(archive),n=len(t))))
print(proof.read_text())
"""
if __name__=='__main__':
 if not (target/'run.json').exists():record(target,dict(designs=ids,method='VTK converted and independently verified, no simulation'))
 for k in ids:
  if (target/(k+'.json')).exists():continue
  try:
   m=json.loads(pc('k='+repr(k)+'\ncfg='+repr(rd(target/'run.json'))+'\n'+worker,480).splitlines()[-1])
   f=target/(k+'.tar');pull(f,'restored/'+k+'/'+f.name,m['archive_sha'])
   with tarfile.open(f)as tf:
    assert all(p.name.startswith(m['row']['example']+'/'+k+'.zarr') for p in tf)
    tf.extractall(target/'data',filter='data')
   dump(target/(k+'.json'),m)
   print(now(),k,m['n'],m['row']['plan_split'],'verified',flush=True)
  except Exception:
   traceback.print_exc()
   if k==ids[0]:break
 assert len(list(target.glob('E??_*.json')))==20

