from context import *
import numpy as np,zarr,traceback,resource
from hidennbench.products import common_chidenn as ch
from common_static import TAGS
original=ch.CHiDeNN
def Instrumented(*args,**kw):
  self=original(*args,**kw)
  state.update(nodes=len(self.p_node),p2=int(np.sum(self.p_node==2)),min_p=int(min(self.p_node)),max_cond=float(max(self.cond)),max_patch=int(self.pmax))
  return self
ch.CHiDeNN=Instrumented
ch.SETTINGS={**ch.SETTINGS,'p':2}
import psutil,scipy.sparse as sp
def save_solve(a,b,**kw):
 sp.save_npz(work/'K.npz',a,compressed=False)
 np.save(work/'load.npy',b)
 dump(work/'matrix.json',dict(shape=a.shape,nnz=a.nnz,K=sha(work/'K.npz'),rhs=sha(work/'load.npy'),ordering=kw,order=state))
 print(now(),'stored',work,a.shape,a.nnz,flush=True)
 while psutil.virtual_memory().available<4900*1024**2 or subprocess.run(['tmux','has-session','-t','=cae-v2-panel'],stderr=-3).returncode==0:time.sleep(120)
 if not (work/'v.npy').exists():
  subprocess.run([sys.executable,'-B',str(V/'src/factor.py'),str(work)],check=True)
 return np.load(work/'v.npy')
ch.spsolve=save_solve
def run(e,i):
 global work
 tag,folder,params=TAGS[e];k='%s_test_%04d'%(e,i)
 d=V/'out/p_matrix'/k
 work=d
 if (d/'paired.json').exists():return
 ref=H/f'results/{tag}_test_ccx.npz';aux=H/f'results/{tag}_test.npz'
 old=H/f'work/common_static/{k}.npz'
 assert sha(old)==next(a['sha256']for a in rows(REP/f'chidenn_{e}.csv') if a['run_id']==k)
 assert sha(ref)==rd(REP/f'{e}.json')['ccx_sha256']
 g=zarr.open_group(str(COMP/'work/stores'/folder/(k+'.zarr')),mode='r')
 z=np.load(ref);mu=z['mu'][i];y=z['U'][i];iz=int(z['iz']);free=np.load(aux)['free']
 np.testing.assert_array_equal(g['fields/displacement'][0].ravel()[free],y.astype('f'))
 state.clear();q=record(d,dict(solver=sha(P(ch.__file__)),baseline=sha(old),reference=sha(ref),case=k,degree=ch.DEGREE,settings=ch.SETTINGS))
 print(now(),'start',k,flush=True);t=time.monotonic()
 u,details=ch.solve(e,g['mesh/coords'][:].astype(float),g['mesh/tets'][:].astype(np.int64),g['mesh/elem_part'][:],mu,free)
 def measure(v):return dict(rel_l2_pct=100*np.linalg.norm(v-y)/np.linalg.norm(y),abs_um=abs(v[iz]-y[iz])*1000)
 ans=dict(p1=measure(np.load(old)['u']),p2=measure(u),settings=state,diagnostics=details,seconds=time.monotonic()-t)
 np.savez_compressed(d/'p2.npz',u=u)
 dump(d/'paired.json',ans);print(now(),k,ans,flush=True)
 result=V/'out/p_refine_stream'/k/'paired.json'
 if not result.exists():dump(result,dict(ans,provenance=str(d),commit=commit()))
 rows1=[(p.parent.name,rd(p))for p in sorted((V/'out/p_matrix').glob('*/paired.json'))]
 (V/'out/status06.md').write_text('### 자체 C-HiDeNN 진단'+chr(10)+chr(10).join(f"- {k} 상대 L2 {z['p1']['rel_l2_pct']:.3f}% → {z['p2']['rel_l2_pct']:.3f}% (p=1 → 2)"for k,z in rows1))
if __name__=='__main__':
 state={};resource.setrlimit(resource.RLIMIT_AS,(5300*1024**2,5300*1024**2))
 for e,i in [('E9',16),('E8',0),('E9',24),('E9',32)]:
  while psutil.virtual_memory().available<4000*1024**2:time.sleep(90)
  try:run(e,i)
  except Exception:
   traceback.print_exc()
   if e=='E9'and i==16:break

