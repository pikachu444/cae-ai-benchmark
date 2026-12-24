"""Preliminary CAD review. Screen noncoplanar triangle crossings against reference surfaces. No solving or FE meshing."""
import make as m, numpy as np,json,sys,collections
tol=.025
def cutline(a,d,u):
    c=np.sum(a*u[:,None,:],-1)
    r=np.roll(c,1,axis=1);s=np.roll(d,1,axis=1)
    t=(r*d-c*s)/np.where(d!=s,d-s,1)
    mask=(d*s<=0)&(d!=s)
    return np.where(mask,t,np.inf).min(1),np.where(mask,t,-np.inf).max(1)
def norm(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-16)
def normals(a):return norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]))
def crossing(a,b):
    p=normals(a);q=normals(b)
    d=((a-b[:,:1])*q[:,None,:]).sum(-1)
    e=((b-a[:,:1])*p[:,None,:]).sum(-1)
    k=(d.min(1)<-tol)&(d.max(1)>tol)&(e.min(1)<-tol)&(e.max(1)>tol)
    if not k.any():return 0
    u=norm(np.cross(p[k],q[k]))
    if k.any():print(a[k].mean((0,1)),b[k].mean((0,1)),b[k].min((0,1)),b[k].max((0,1)))
    c,f=cutline(a[k],d[k],u);g,h=cutline(b[k],e[k],u)
    return int(np.sum(np.minimum(f,h)-np.maximum(c,g)>tol))
def compare(i):
 m.cid=i;m.pieces=[];m.comps=[]
 [m.one,m.two,m.three,m.four,m.five,m.six,m.seven,m.eight][i-1]()
 pairs=[];new=[];orig=[]
 for stage,name,col,shift,det,v,f,tag in m.pieces:
    if stage=='A' or i==7: continue
    pts=v.astype(float)
    if tag.startswith('module'):pts[:,0]+=int(tag[6:])
    (new if tag=='CAD' else orig).append((name,det,pts.min(0),pts.max(0),pts,f))
 count=0
 for n,_,lo,hi,v,f in new:
    for r,hidden,mn,mx,p,g in orig:
        if (lo>mx-tol).any() or (hi<mn+tol).any():continue
        count+=1
        a=v[f];b=p[g];b=b[((b.min(1)<=hi)&(b.max(1)>=lo)).all(1)]
        if not len(b):continue
        l=b.min(1);h=b.max(1);nr=0
        for chunk in np.array_split(a,1+len(a)*len(b)//150000):
            j,k=np.where(((chunk.min(1)[:,None,:]<=h)&(chunk.max(1)[:,None,:]>=l)).all(-1))
            if len(j):nr+=crossing(chunk[j],b[k])
        if nr:pairs.append([n,r,int(hidden),nr])
 print(i,count,len(pairs),pairs,flush=True)
 (m.out/'work'/('%02d.fit.json'%i)).write_text(json.dumps(dict(candidate_pairs=count,crossings=pairs,tolerance_mm=tol),ensure_ascii=False))
for i in map(int,sys.argv[1:]):compare(i)
