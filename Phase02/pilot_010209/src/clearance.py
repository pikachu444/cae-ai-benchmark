from gener import *
import mesher.contact as co
def examine(M, *args,**kwargs):
 xyz=np.array(M.nodes);qq=np.array(M.quads)
 for pid in [1,3,4]:
  ids=qq[qq[:,0]==pid,1:]-1
  a=ids[:,(0,1,2,0,2,3)].reshape(-1,3);g=xyz[a[a[:,1]!=a[:,2]]]
  if pid==4:
   for key,t in enumerate(T):
    small=[]
    for i,r in enumerate(g):
     l=co._box_distances2((t.min(1),t.max(1)),(r.min(0),r.max(0)))
     for j in np.where(l<2.2**2)[0]:
      d=co._triangle_distance2(r,t[j])**.5
      if d<2.1:small.append((d,i,j))
    print(key,len(small))
    for dd,i,j in sorted(small)[:3]:print(dd,np.round(g[i],1),np.round(t[j],1))
  else:T.append(g)
T=[];Model.write=examine
build('01','dummy','B',10)
