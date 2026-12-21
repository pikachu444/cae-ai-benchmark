"""SICN and matched response audit for only the two registered training panels."""
from context import *
import numpy as np,shutil,traceback,psutil
R=P(__file__).resolve().parents[1]
root=R/'out/sensitivity';msg=R/'out/status12.md'
groups=[a for a in rows(R/'conf/split.csv') if a['group']=='09train0']
assert len(groups)==2 and all(a['split']=='train' for a in groups)
ref=np.linalg.inv([[1.,0.,0.],[.5,np.sqrt(.75),0],[.5,1/np.sqrt(12),np.sqrt(2/3)]])
def quality(y):
 j=ref@(y[...,1:,:]-y[...,0:1,:]);d=np.linalg.det(j)
 a,b,c=[j[...,i,:]for i in range(3)]
 adj=np.stack([np.cross(a,b),np.cross(b,c),np.cross(c,a)],-2)
 return 3*d/(np.linalg.norm(j,axis=(-2,-1))*np.linalg.norm(adj,axis=(-2,-1)))
def improve(z):
 x=z['xyz'].copy();orig=x.copy();cells=z['PANEL']-1;A=cells[:,:4]
 fixed=np.unique(np.concatenate([z[k].ravel()-1 for k in ['edge','sym','PAD','FRAME','BUSH']]))
 old=quality(x[A]);assert min(old)>0
 # Only interior XY variables, preserving each of the four 0.2 mm layers.
 a=np.arange(24)*np.pi/12;delta=np.vstack([np.column_stack([np.cos(a),np.sin(a),np.zeros_like(a)])*s for s in [.06,.11,.17,.23,.30]])
 changes=[]
 for i in np.argsort(old)[:(old<.03).sum()]:
  if quality(x[A[i]])>=.03:continue
  best=(float(quality(x[A[i]])),None)
  for n in A[i]:
   if n in fixed or not -4.54<x[n,2]<-3.76:continue
   b=A[(A==n).any(1)];trial=np.broadcast_to(x[b],(len(delta),len(b),4,3)).copy()
   trial[:,b==n,:]+=delta[:,None,:]
   m=quality(trial).min(1);k=m.argmax()
   if m[k]>best[0]:best=(m[k],int(n),delta[k])
  if best[1] is not None:
   x[best[1]]+=best[2];changes.append(best[1]+1)
 for k,(i,j)in enumerate([(0,1),(1,2),(2,0),(0,3),(1,3),(2,3)]):
  mids=cells[:,4+k];affected=(x[A[:,i]]!=orig[A[:,i]]).any(1)|(x[A[:,j]]!=orig[A[:,j]]).any(1)
  assert np.allclose(orig[mids],(orig[A[:,i]]+orig[A[:,j]])/2,atol=1e-7,rtol=0)
  x[mids[affected]]=((x[A[:,i]]+x[A[:,j]])/2)[affected]
 new=quality(x[A]);assert np.array_equal(x[fixed],orig[fixed])and np.array_equal(x[:,2],orig[:,2])
 def vol(v):
  y=v[A];return np.linalg.det(y[:,1:]-y[:,0:1]).sum()/6
 assert abs(vol(orig)-vol(x))<1.e-7 and min(new)>min(old) and min(new)>0
 return x,dict(min_before=float(min(old)),min_after=float(min(new)),below03=int((old<.03).sum()),remaining=int((new<.03).sum()),corner_nodes_1=changes,max_move_mm=float(np.linalg.norm(x-orig,axis=1).max()),worst_centroid_mm=orig[A[old.argmin()]].mean(0).tolist())

def stage(a):
 name=a['key']+'_L4_H30';src=root/name;tag=name+'_Q1';d=root/tag
 if (d/'audit.json').exists():return
 z=dict(np.load(src/'mesh.npz'));original=rd(src/'mesh.json')
 x,q=improve(z);assert q['remaining']==0 and abs(q['min_before']-original['minSICN']['PANEL'])<1.e-9
 assert sha(src/'fe.inp')==original['inp']
 lines=(src/'fe.inp').read_text().splitlines();start=lines.index('*NODE')+1
 changed=np.flatnonzero(np.any(x!=z['xyz'],1))
 for i in changed:
  assert int(lines[start+i].split(',')[0])==i+1
  lines[start+i]='%d, %.12g, %.12g, %.12g'%(i+1,*x[i])
 cfg=dict(commit=commit(R),script=sha(__file__),solver=sha(shutil.which('ccx')),split=sha(R/'conf/split.csv'),src=sha(src/'fe.inp'),mesh=sha(src/'mesh.npz'),tag=tag,trigger=.03)
 d.mkdir(exist_ok=False)
 dump(d/'run.json',dict(config=cfg,config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),at=now(),commit=commit(R)))
 (d/'fe.inp').write_text('\n'.join(lines)+'\n')
 z['xyz']=x;np.savez_compressed(d/'mesh.npz',**z)
 dump(d/'mesh.json',dict(original,tag=tag,inp=sha(d/'fe.inp'),minSICN=dict(original['minSICN'],PANEL=q['min_after'])))
 report=dict(**q,mesh=sha(d/'mesh.npz'),inp=sha(d/'fe.inp'),changed_nodes=len(changed))
 print(now(),tag,report,flush=True);dump(d/'audit.json',report)
def publish():
 s=['### 09 학습용 패널의 형상·하중 고정 검사','- 패널 내부 절점과 해당 중간 절점만 재배치했습니다. 두께 4층, 접합·경계 절점, 하중과 요소 연결은 그대로입니다. 아래 처짐은 패널의 최대 절대 z 변위입니다.']
 for a in groups:
  base=a['key']+'_L4_H30';d=root/(base+'_Q1');q=rd(d/'audit.json')
  b=rd(root/base/'result.json')['panel_mm']
  h=f"- 구조 {a['layout']}의 SICN 0.03 미만 {q['below03']}개를 점검했습니다. 최소값 {q['min_before']:.6f} → {q['min_after']:.5f}. 선형 {b:.7f} mm."
  for key,label in [(base+'_NL','NLGEOM'),(base+'_Q1','절점 재배치 후 선형')]:
   p=root/key/'result.json'
   if p.exists():
    r=rd(p);assert abs(r['rf_z_half_N']-2.)<.001 and sha(p.parent/'fe.inp')==r['deck']
    v=r['panel_mm'];h+=f' {label} {v:.7f} mm ({100*(v/b-1):+.3f}%).'
   else:h+=f' {label} 검산 전.'
  s.append(h)
 msg.write_text('\n'.join(s))
if __name__=='__main__':
 try:
  for a in groups:stage(a)
  publish()
  while not (R/'out/panel.csv').exists():time.sleep(60)
  publish()
  from pair09 import panel,measure
  for a in groups:
   tag=a['key']+'_L4_H30_Q1';d=root/tag
   assert panel.config(tag)[-1]==d
   check=rd(d/'audit.json');c=rd(d/'run.json')['config']
   assert sha(d/'mesh.npz')==check['mesh']and sha(d/'fe.inp')==check['inp'] and sha(__file__)==c['script'] and sha(shutil.which('ccx'))==c['solver']
   if not (d/'run.log').exists():
    while psutil.virtual_memory().available<4900*1024**2 or shutil.disk_usage(d).free<20*2**30:time.sleep(100)
    panel.solve(tag)
   assert 'Job finished' in (d/'run.log').read_text()
   if not (d/'result.json').exists():dump(d/'result.json',measure(d))
   publish()
 except Exception:
  traceback.print_exc()
  with msg.open('a')as f:print('\n- 09 메시 대조 보류. logs/quality09.log 확인 필요.',file=f)
  raise
