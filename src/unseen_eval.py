from context import *
from hidennbench.impact_data import parse_deck
import common_impact as one,common_assembly as multi
import numpy as np,zarr,traceback
root=V/'out/unseen'
lock=rd(root/'lock.json')
lib=root/'v2.so'
def evaluate(q):
 k=q['id'];p=root/k;d=p/'eval';receipt=rd(p/'receipt.json')
 if not receipt['accepted'] or (d/'result.json').exists() or (d/'failed.json').exists():return
 assert sha(lib)==lock['lib'] and sha(p/'reference.tar')==receipt['sha']
 assert sha(p/(k+'.k'))==q['deck']and sha(p/(k+'.json'))==q['json']
 for f in [P(one.__file__),P(multi.__file__),H/'src/hidennbench/impact_data.py',H/'src/hidennbench/shell_patch.py']:
  assert sha(f)==lock['settings']['solver_src'][f.name]
 m=rd(p/(k+'.json'));a=parse_deck((p/(k+'.k')).read_bytes(),m)
 g=zarr.open_group(str(p/'reference'/(k+'.zarr')),mode='r')
 t=g['time'][:].astype(float)
 assert t[0]==0 and np.all(np.diff(t)>0)
 np.testing.assert_array_equal(a['quad'],g['mesh/shells'][:])
 np.testing.assert_allclose(a['x'],g['mesh/coords'][:],atol=.00055,rtol=0)
 a.update(params=m['params'],parts=m['parts'],time=t,node_part=g['mesh/node_part'][:])
 body=~np.isin(a['node_part'],[p['id']for p in a['parts']if p['rigid']])
 step=lock['settings']['step_ms']
 record(d,dict(q=q,lock=sha(root/'lock.json'),so=sha(lib),step_ms=step,reference=receipt['sha']))
 start=time.perf_counter();print(now(),'predict',k,flush=True)
 if k.startswith('E04'):
  b,h,tools,bc,moving=one.inputs_for_run(a)
  pred,diag=one.simulate(lib,a['x'],b,h,a['material'],tools,bc,moving,m['params']['mass'],m['params']['velocity'],t,step)
 else:pred,diag=multi.compute(a,lib,step)
 duration=time.perf_counter()-start
 np.savez_compressed(d/'u.npz',pred=pred,diag=diag,time=t,body=body)
 y=g['fields/displacement'][:].astype(float);err=(pred-y)[1:,body]
 def peak(x):
  u=np.linalg.norm(x[:,body],axis=2).max(1)
  return dict(max_mm=float(max(u)),time_ms=float(t[u.argmax()]),max_neg_z_mm=float(-x[:,body,2].min()))
 result=dict(id=k,rmse_mm=float(np.sqrt(np.mean(err**2))),sse=float((err**2).sum()),n=err.size,fe=peak(y),prediction=peak(pred),seconds=duration,energy_min=float(diag[1:,8].min()),energy_max=float(diag[1:,8].max()),output_sha=sha(d/'u.npz'))
 dump(d/'result.json',result);print(now(),k,result,flush=True)
if __name__=='__main__':
 assert sha(root/'lock.json')==sha(V/'conf/unseen.json')
 while True:
  complete=0
  for a in lock['designs']:
   p=root/a['id']
   if not (p/'receipt.json').exists():continue
   try:evaluate(a)
   except Exception as ex:traceback.print_exc();dump(p/'eval/failed.json',dict(at=now(),error=str(ex)))
   complete+=1
  verified=list(root.glob('E*/eval/result.json'));errors=list(root.glob('E*/eval/failed.json'))
  (V/'out/status04.md').write_text(f"- 자체 C-HiDeNN 독립 설계 계산 및 FE 대조 {len(verified)}/14. 계산 확인 필요 {len(errors)}건. 상용 HiDeNN-AI 실측 없음.")
  if complete==len(lock['designs']):break
  time.sleep(90)

