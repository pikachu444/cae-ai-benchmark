"""Crashtral lite-5M on the E8 chip: fixed input constants (100 mm, 4 mm, 8-2048 mm) vs constants measured on the training mesh."""
import sys,json,time,os; import numpy as np, torch
from pathlib import Path
from pack import *; import solid16; from packsolid10 import make,ORDER; from pack10 import Sums; from nemo8.reference import standard
mode,N=sys.argv[1],int(sys.argv[2]); torch.set_num_threads(int(sys.argv[3])); names=["die_half_width","mold_cap","E_sub","alpha_sub","E_mold","alpha_mold"]
from armadillo.mixed import MixedMesh; MixedMesh.tets=None  # the crashbench copy here has no such field
R=Path('/tmp/chip'); R.mkdir(exist_ok=True)
if not (R/'E8.pt').exists():
    z=np.load('audit/chipset.npz'); ids=[f'c{i:03d}' for i in range(len(z['X']))]; val=ids[5::6]; tr=[i for i in ids if i not in val]
    # solver order of midside nodes -> the CalculiX order that production expects
    c=z['tets'].astype(int); X=z['X'][0]; pick=[]
    for a,b in ORDER:
        mid=(X[c[:,a]]+X[c[:,b]])/2; d=np.stack([np.abs(X[c[:,k]]-mid).sum(1) for k in range(4,10)]); assert d.min(0).max()<1e-4; pick.append(c[np.arange(len(c)),4+d.argmin(0)])
    t=np.column_stack([c[:,:4]]+pick); part=np.asarray(z['part'])-1; su,sp=Sums(),[]
    for i,r in enumerate(ids):
        a=make(r,z['X'][i],t,part,z['mu'][i],z['U'][i],names); torch.save(a,R/(r+'.pt'))
        if r in tr: su.add('position',a['mesh']['coords']); su.add('u',a['u']); sp.append(a['parameters'])
        if i==0: print('interp %',a['interpolation_rel_pct'],'geom',a['geometry_lift_mm'])
    P=torch.stack(sp); s={k:su.get(k) for k in('position','u')}; s['params']=(P.mean(0).float(),P.std(0,correction=0).clamp_min(1e-10).float())
    torch.save(dict(train=tr,val=val,params=names,stats=s,norm=dict(mu=s['u'][0][None],s=s['u'][1].square().mean().sqrt()[None],eps=None,vm=None)),R/'E8.pt')
d=torch.load(R/'E8.pt',weights_only=True); a=torch.load(R/(d['train'][0]+'.pt'),weights_only=True)
x=a['mesh']['coords']; e=a['route']['edge_pairs']; h=float((x[e[:,0]]-x[e[:,1]]).norm(dim=1).median()); s=float(d['stats']['position'][1].square().mean().sqrt())
base=solid16.solid_config
def cfg(*k):
    c=base(*k)
    if mode=='fit': c.update(position_scale_mm=s,element_scale_mm=h,rope_wavelength_mm=[2*h,512*h])
    return c
solid16.solid_config=cfg
m=solid16.Solid16(R,dict(model='lite-5M',ex='E8',role='main',updates=8000,batch=1,seed=41,rate=6e-4),'cpu'); m.total=N; t0=time.time()
print(mode,{k:m.cfg[k] for k in('position_scale_mm','element_scale_mm','rope_wavelength_mm')},'u sd',d['stats']['u'][1].tolist(),flush=True)
for i in range(1,N+1):
    l=m.update(i)
    if i in(1,5,20,100): print(i,round(l,3),round(time.time()-t0,1),flush=True)
    if i%max(1,N//2)==0:
        v=m.validation(lambda:None); print(mode,i,'val % mean',round(np.mean([r['rel_pct'] for r in v]),3),'rmse um',round(1000*np.mean([r['rmse_mm'] for r in v]),3),round(time.time()-t0),flush=True)
json.dump(dict(mode=mode,N=N,val=v),open(f'fits/chip_{mode}_{N}.json','w'))
