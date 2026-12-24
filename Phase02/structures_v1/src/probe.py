import make as m, numpy as np
def sample(t,axis):
 global tri
 tri={}
 for g,n,v,f,_,md in m.source('%02d'%t)[0]:
  key=md['id']-2000000
  tri[key]=v[f][:,:,[i for i in range(3) if i!=axis]+[axis]].astype('d')
def ray(d,e,keys=None,lo=-1e4,hi=1e4):
    ans={}
    for key,t in tri.items():
        if keys and key not in keys: continue
        b=t[((t.min(1)[:,:2]<=[d,e])&(t.max(1)[:,:2]>=[d,e])).all(-1)]
        if not len(b):continue
        a=b[:,0,:];i=b[:,1,:]-a;j=b[:,2,:]-a;w=[d,e]-a[:,:2]
        cp=lambda u,v:u[:,0]*v[:,1]-v[:,0]*u[:,1]
        f=cp(i,j)
        with np.errstate(divide='ignore',invalid='ignore'):
          p=cp(w,j)/f;q=cp(i,w)/f
          z=a[:,2]+i[:,2]*p+j[:,2]*q
          z=z[(p>=0)&(q>=0)&(p+q<=1)&(z>lo)&(z<hi)]
        if len(z):ans[key]=sorted(z)
    return ans
def pr(x,y,*args):print(x,y,' '.join(str(k)+'='+','.join(str(round(float(z),1)) for z in v) for k,v in ray(x,y,*args).items()))
if __name__=='__main__':
 sample(1,1)
 for x in range(-496,-395,20):
  for z in (421,450,488,500):pr(x,z,[166,168])
 sample(2,0)
 for y in (479,-479):
  for v in [-39,0,39]:
   for z in (420,460,510):pr(y+v,z,[115,119,120,123,135,137,132])
 sample(3,1)
 for x in (-2154,-2120,-2090,-2040,-1980,-1900,-1690,-1450,-1320,-1270):
  for h in (-34,15,74):pr(x,int(410+(x+2148)*238/872+h),None,730,880)
 sample(5,2)
 for x in [-835,-795,-760,-720,-650,-580]:
  for y in (564,510,455,370,290,0):pr(x,y,None,750,1050)

