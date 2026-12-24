from peaks import *
def hull(x,t):
 # Enumerate all subsets of the 5 cases. A convex projection is in one of their affine spans.
 best=None
 for j in range(1,len(x)+1):
  for ix in itertools.combinations(range(len(x)),j):
   a=x[list(ix)]
   b=a[0]
   z=np.linalg.lstsq((a[1:]-b).T,t-b,rcond=None)[0]
   w=np.r_[1-z.sum(),z]
   if w.min()<-1e-9:continue
   q=w@a;d=float(np.linalg.norm(q-t))
   if best is None or d<best[0]:best=(d,q,ix,w)
 assert best
 return best
def run():
 table=[]
 for tag in ['D01A','D01B','D02A','D02B']:
  p=[get(P('dyn')/(tag+str(j))/(tag+str(j)+'.json'))['params']for j in range(7)]
  x=np.array([[(z['velocity']-10)/2,(z['gauge']-1)/.08,z['design']]for z in p])
  for j in [5,6]:
   d,proj,ix,w=hull(x[:5],x[j]);k=tag+str(j)
   table.append(dict(k=k,v_mps=p[j]['velocity'],gauge=p[j]['gauge'],design=p[j]['design'],in_hull=d<1e-7,distance_normalized=d,matched_train_ids=' '.join(map(str,np.flatnonzero(x[:5,2]==x[j,2]))),same_design_domain_dist=hull(x[:5][x[:5,2]==x[j,2]],x[j])[0],projected=proj.tolist(),projected_ids=ix,projected_weights=w.tolist()))
 print([(r['k'],r['in_hull'],round(r['distance_normalized'],4))for r in table])
 save('design_domain',table)
if __name__=='__main__':run()
