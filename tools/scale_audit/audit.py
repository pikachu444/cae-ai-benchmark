"""Scale audit of one dynamic example from solved TRAINING designs. Uses the production adapters."""
import sys,json,glob
from pathlib import Path
import numpy as np, torch
import pack
from pack import *
from nemo8.autoregressive import operators,targets,noisy_pair
from nemo8.reference import preset
from ar9 import pair
R_=preset('meshgraphnet_ar'); H=Path('/home/user/tools/tmax')
def rec(path):
    z=np.load(path); rid=Path(path).stem; ex=rid[:3]
    xyz=torch.tensor(z['xyz']); sh=torch.tensor(z['shells']).long(); part=torch.tensor(z['part']).long(); th=torch.tensor(z['thickness'])
    mat=torch.ones(len(sh),dtype=torch.long); mat[torch.isin(part,torch.tensor(z['rigid']).long())]=3
    if (ex=='E07'): pass
    npart=torch.zeros(len(xyz),dtype=torch.long); npart[sh]=part[:,None]
    prs=torch.tensor(z['pairs']).long() if 'pairs' in z else torch.zeros((0,2),dtype=torch.long)
    m=Mesh(xyz,sh,part,th,npart,mat,prs,part.unique(),rid)
    b=body(m,CFG); moving=(npart==2)&~b; fixed=~(moving|b); fixed[torch.tensor(z['fixed']).long()]=True
    free=(~fixed)[:,None].expand(-1,3).clone(); free[moving,:2]=False
    kind=torch.zeros_like(npart); kind[fixed]=1; kind[moving]=2
    t=torch.tensor(z['t']); r=INDEX.get(rid,dict(tags='')); keep=torch.where(regular_frames(t,CFG))[0].tolist()
    if ex=='E02' and 'wall_ke_stop' in r['tags']: keep=[i for i in keep if float(t[i])<=float(r['t_ke_1pct'])+1e-4]
    u=torch.tensor(z['u'][[0]+keep]); u=u-u[:1]; P=params(json.loads(str(z['params'])))
    S=mesh_edges(sh,len(xyz),False,prs); scale=relative(xyz,S)[:,-1].median()/R_['radius']
    ref=xyz/scale; before=ref.clone(); before[moving,2]+=2*P[0]*10/scale
    g=dict(reference=ref,structural=S,normal=~fixed,free=free,type=kind,before=before,scale=scale,body=b,moving=moving,prescribed=ref)
    a=attach(dict(mesh=m,params=P,thickness=nodal(sh,th,len(xyz)),route=prepare(m,CFG),ar=g,adj=mesh_edges(sh,len(xyz),welds=prs)),ex,None)
    return dict(rid=rid,xyz=xyz,u=u,g=g,b=b,local=a['route']['shared'],p=a['params'],moving=moving,fixed=fixed,edge=float(scale*.05))
def audit(ex):
    fs=sorted(glob.glob(str(H/f'audit_out/{ex}_*.npz'))) or [f for f in sorted(glob.glob(str(H/f'train_out/{ex}_*.npz'))) if INDEX.get(Path(f).stem,{}).get('split')=='train'][::4]
    S=[rec(f) for f in fs]; o=dict(ex=ex,designs=len(S))
    pos=moments([a['u']+a['xyz'] for a in S],'train'); sd=pos[1]
    n=lambda k:sum(float(a[k].float().mean()) for a in S)/len(S)
    o.update(loss_body=n('b'),loss_moving=n('moving'),loss_fixed=sum(float((a['fixed']).float().mean()) for a in S)/len(S),frames=[min(len(a['u'])-1 for a in S),max(len(a['u'])-1 for a in S)])
    o['frames_scored']=[k//4 for k in o['frames']]
    ms=lambda f:(sum(float(f(a)) for a in S)/len(S))**.5
    ub=lambda a:a['u'][1:,a['b']]
    o['pos_sd']=[round(float(v),2) for v in sd]; o['u_rms_axis']=[round(ms(lambda a:ub(a)[...,i].square().mean()),3) for i in range(3)]
    num=sum(float((ub(a)/sd).double().square().sum()) for a in S);den=sum(ub(a).numel() for a in S); o['direct_target_body']=(num/den)**.5
    num=sum(float((a['u'][1:]/sd).double().square().sum()) for a in S);den=sum(a['u'][1:].numel() for a in S); o['direct_target_all']=(num/den)**.5
    ax=torch.tensor(o['u_rms_axis'])**2; w=ax/sd**2; o['metric_share_axis']=[round(float(v),2) for v in ax/ax.sum()]; o['loss_share_axis']=[round(float(v),2) for v in w/w.sum()]
    e=sum(float((a['u'][1:,a['moving']]/sd).double().square().sum()) for a in S)/sum(float((a['u'][1:]/sd).double().square().sum()) for a in S); o['direct_target_energy_impactor']=e
    # temporal: first/last per-frame RMS (lite scale s_tau)
    T=min(len(a['u']) for a in S); st=[(sum(float((a['u'][j,a['b']]-a['u'][j,a['b']].mean(0)).square().mean()) for a in S)/len(S))**.5 for j in range(1,T)]
    o['lite_scale_mm']=[round(st[0],4),round(max(st),3)]
    # MGN-AR
    V,O,OB,imp=[],[],[],[]; W=[]; steps=0
    for a in S:
        for j in range((len(a['u'])-1)//4):
            r=pair(a['g'],a['u'],j); y=targets(r['previous'],r['current'],r['future']); steps+=1
            V.append((r['current']-r['previous'])); O.append(y[a['g']['normal']]); OB.append(y[a['b']&~a['fixed']]); imp.append(y[a['moving'],2])
        k=(len(a['u'])-1)//4-1; r=pair(a['g'],a['u'],k); W.append((operators(r['reference'],r['current'],r['structural'],.05)[0].shape[1])/2)
    O=torch.cat(O);OB=torch.cat(OB);V=torch.cat(V);imp=torch.cat(imp); so=O.std(0,correction=0)
    o['ar_unit_mm']=round(float(S[0]['g']['scale']),1); sc=S[0]['g']['scale']
    o['ar_noise_mm']=round(float(R_['sigma']*sc),3); o['ar_output_sd_mm']=[round(float(v),3) for v in so*sc]
    o['ar_noise_over_output']=[round(float(1.1*R_['sigma']/v),3) for v in so]
    r2=[(1.1*R_['sigma']/float(v))**2 for v in so]; o['ar_noise_loss_share']=round(sum(r2)/(sum(r2)+3),3); sv=V[torch.cat([a['g']['normal'].repeat((len(a['u'])-1)//4) for a in S])].std(0,correction=0); o['ar_noise_over_velocity']=[round(float(R_['sigma']/v),3) for v in sv]
    o['ar_target_body']=float((OB/so).square().mean()**.5); 
    fz=a['g']['free']; tot=float((O/so).square()[:, :].sum()); o['ar_loss_energy_impactor']=round(float((imp/so[2]).square().sum())/tot,3)
    o['ar_velocity_max_z']=round(float(((V-V.mean(0))/V.std(0)).abs().max()),1); o['ar_contacts_end']=round(sum(W)/len(W),0); o['ar_steps']=o['frames_scored'][1]
    L=torch.cat([a['local'] for a in S]); nm=['gauge_mm']+['mat%d'%i for i in range(4)]+['barrier/100']+['nx','ny','nz','free0','fix','mov','fx','fy','fz']+['part%d'%i for i in range(1,9)]+['weld_n','weld_dx','weld_dy','weld_dz']
    o['local_absmax']={k:round(float(v),2) for k,v in zip(nm,L.abs().amax(0)) if k in('gauge_mm','barrier/100','weld_n','weld_dx','weld_dy','weld_dz')}; o['local_nan']=bool(~torch.isfinite(L).all())
    nb=torch.cat([(a['xyz'][a['b']]-a['xyz'][a['b']].mean(0))/100 for a in S]); o['lite_node_rms']=[round(float(v),3) for v in nb.square().mean(0).sqrt()]
    o['x_absmax']=round(max(float(standard(a['xyz'],pos).abs().max()) for a in S),2); o['rest100_absmax']=round(max(float(a['xyz'].abs().max()) for a in S)/100,2); o['edge_mm']=round(S[0]['edge'],2)
    X=torch.stack([a['p'] for a in S]).double(); v=X.amax(0)-X.amin(0)>1e-5; o['design_channels_varying']=[n_ for n_,k in zip(vector_names(ex),v.tolist()) if k]
    raw=[json.loads(str(np.load(f)['params'])) for f in fs]; o['design_params_varying']=[k for k in raw[0] if isinstance(raw[0][k],(int,float)) and max(r[k] for r in raw)-min(r[k] for r in raw)>1e-6]
    return o
if __name__=='__main__':
    torch.set_num_threads(1); Path('audit').mkdir(exist_ok=True)
    for ex in sys.argv[1:]:
        o=audit(ex); json.dump(o,open(f'audit/{ex}.json','w'),indent=1); print(json.dumps(o),flush=True)
