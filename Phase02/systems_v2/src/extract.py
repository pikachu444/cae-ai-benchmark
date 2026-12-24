from pathlib import Path as P
import numpy as np,pickle,os
os.chdir(P(__file__).resolve().parents[1])
b=P('work/mesh1.mphbin').read_bytes()
def extract(idx,n,t):
 vals=[]
 for _ in range(n):
  size,=np.frombuffer(b,'<i4',1,idx);idx+=4;assert 0<size<1000000,size
  vals.append(np.frombuffer(b,t,size,idx));idx+=np.dtype(t).itemsize*size
 return np.stack(vals,1),idx
p,end=extract(98,3,'<d')
assert p.shape==(27504,3) and end==660206 and np.isfinite(p).all()
tri,t=extract(b.find('tri'.encode('utf-32-le'))+16,3,'<i4');tet,j=extract(b.find('tet'.encode('utf-32-le'))+16,4,'<i4')
assert tri.shape==(54472,3) and tet.shape==(69089,4)
ids,j=extract(j+12,1,'<i4');ids=ids.flatten()
print('volume',np.unique(ids),len(b)-j)
root=np.arange(len(p))
def find(k):
 while root[k]!=k:root[k]=root[root[k]];k=root[k]
 return k
for a,c,d in tri:
 a=find(a);root[find(c)]=root[find(d)]=a
tags=np.array([find(i) for i in range(len(p))])
out=[]
for i,k in enumerate(np.unique(tags[tri[:,0]]),1):
 f=tri[tags[tri[:,0]]==k]
 u,g=np.unique(f.flatten(),return_inverse=True);v=p[u]
 parts=np.unique(ids[tags[tet[:,0]]==k])
 print(i,len(f),np.round(v.min(0),2),np.round(v.max(0),2),parts)
 out.append((i,v,g.reshape(-1,3),parts))
pickle.dump(out,open('work/tub.pkl','wb'))

