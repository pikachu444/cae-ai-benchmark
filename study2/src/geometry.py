import sys,os,json,pickle
from pathlib import Path as P
import numpy as np
base=P(__file__).resolve().parents[1];os.chdir(base);sys.path.insert(0,str(base))
from mesher.common import Model
v,parts,faces,_=pickle.load(open('../build/yaris.pkl','rb'))
def build(k,label,layout,vel,gauge,design):
 m=Model('P2_'+k,dict(run_id=label,material='DP590',friction=.16,layout=layout,gauge=gauge,design=design))
 def take(pid,num,t,clamp=False):
  f=faces[num+2000000];f=f[v[f][:,:,0].mean(1)>-681]
  m.part(pid,'Yaris_'+str(num),t)
  mp={}
  for i in np.unique(f):
   x,y,z=map(float,v[i]);mp[i]=m.node(pid,(y,z,x))
   if clamp and x<=-668:m.fixed.append(mp[i])
  m.quads.extend((pid,*[mp[i] for i in row]) for row in f)
 def mesh(pid):
  cache={}
  def nd(x,y,z):
   q=tuple(round(float(d),6) for d in (y,z,x))
   if q not in cache:cache[q]=m.node(pid,q)
   return cache[q]
  return nd
 used=set(m.fixed)
 def weld(a,b,locations,maxlen):
  xyz=np.asarray(m.nodes);pa=m.parts[a];pb=m.parts[b]
  for loc in locations:
   d=np.linalg.norm(xyz[np.array(pa)-1]-loc,axis=1)
   best=None
   for j in np.argsort(d)[:22]:
    i=pa[j]
    if i in used or i in m.fixed:continue
    r=np.linalg.norm(xyz[np.array(pb)-1]-xyz[i-1],axis=1)
    for l in np.argsort(r)[:2]:
     if pb[l] in used or r[l]>maxlen:continue
     obj=(r[l]+.42*d[j],i,pb[l])
     if best is None or obj<best:best=obj
   if best:
    _,i,h=best;m.weld(i,h);used.update([i,h])
 def platen(y0,y1,z0,z1):
  x=max(p[2] for p in m.nodes)+2.6
  m.grid(2,[[m.node(2,(float(y),float(z),x)) for y in np.linspace(y0,y1,int((y1-y0)/15)+2)]for z in np.linspace(z0,z1,15)])
 if k=='01':
  take(1,166,1.25*gauge,True);take(3,168,1.25*gauge,True)
  weld(1,3,[(489,z,x)for x in np.linspace(-647,-377,11)for z in [399,525]],6)
  assert len(m.connectors)>=19
  if layout in ['B','D','C']:
   m.part(4,'insert_shell',2.*gauge);nd=mesh(4);yc=460.5;zc=465.5
   ys=[-24,-18,-12,-6,0,6,12,18,24];zs=[-41,-37,-32,-26,-20,-14,-7,0,7,14,20,26,32,37,41]
   left,right=design
   if layout=='C':
    ix=[0,9,18]
    xs=np.interp(np.arange(19),ix,[-495,(left+right)/2,-398])
   else:
    ix=[0,6,9,12,18] if layout=='D' else [0,6,12,18]
    xs=np.interp(np.arange(19),[0,6,12,18],[-495,left,right,-398])
   assert np.min(np.diff(xs))>3.0
   for i in ix:
    for a,b in zip(ys,ys[1:]):
     for h,l in zip(zs,zs[1:]):
      if abs(h+l)>74 and (abs(a+b)>36 or (i==0 and a<0 and h>0)):continue
      if ((a+b)/2)**2+((h+l)/2)**2<15**2:continue
      m.grid(4,[[nd(xs[i],yc+y,zc+z) for y in [a,b]] for z in [h,l]])
   for side in [-1,1]:
    m.grid(4,[[nd(x,yc+side*24,zc+z) for z in zs[2:-2]]for x in xs])
   pts=[(-24,-37),(-18,-37),(-12,-37),(-12,-32),(-12,-26),(-12,-20),(-6,-20),(0,-20),(6,-20),(6,-14),(6,-7),(6,0),(6,7),(6,14),(6,20),(0,20),(-6,20),(-12,20),(-12,26),(-12,32),(-12,37),(-18,37),(-24,37)]
   m.grid(4,[[nd(x,yc+j,zc+h) for j,h in pts]for x in xs])
   for b,side in [(1,-1),(3,1)]:
    q=len(m.connectors)
    weld(4,b,[(yc+side*24,zc+z,x) for x in [-488,-457,-431,-406] for z in [-24,24]],11)
    assert len(m.connectors)-q>=6
  platen(393,545,364,566);mass=65.
 else:
  take(1,132,1.7)
  # Plate thickness and radius are idealized; changes use matching interfaces.
  for side,pid in [(1,3),(-1,4)]:
   yc=479*side;zc=465
   m.part(pid,('L_' if side==1 else 'R_')+dict(A='single_cell',B='four_cell',C='twin_cell')[layout],gauge*2.15)
   nd=mesh(pid);xmid,width=design
   def ring(x,w,h,cap):
    cols=np.linspace(-w/2,w/2,11);rows=np.linspace(-h/2,h/2,13)
    def p(y,z):
     xf=x-.38*side*y if x==-126 else x
     return nd(xf,yc+y,zc+z)
    if cap:
     m.grid(pid,[[p(y,z)for y in cols] for z in rows])
    rim=([(y,rows[0])for y in cols[:-1]]+[(cols[-1],z)for z in rows[:-1]]+[(y,rows[-1])for y in cols[:0:-1]]+[(cols[0],z)for z in rows[:0:-1]])
    return [p(y,z)for y,z in rim],[p(y,0) for y in cols] if layout in ['B','C'] else [],[p(0,z)for z in rows] if layout=='B' else []
   r=[]
   for x in np.linspace(-329,xmid,14):
    r.append(ring(x,72,86,x==-329 or x==xmid))
    if x==-329:m.fixed.extend(m.parts[pid])
   for i,x in enumerate(np.linspace(xmid+6,-159,11)):r.append(ring(x,width,74,i==0))
   for i in range(1,6):
    x=-159+33*i/5
    if i==5:r.append(ring(-126,width,74,True))
    else:
     last=len(m.nodes);rr=ring(x,width,74,False)
     for j in range(last,len(m.nodes)):
      y,z,a=m.nodes[j];m.nodes[j]=(y,z,a-.38*side*(y-yc)*i/5)
     r.append(rr)
   for l in range(dict(A=1,C=2,B=3)[layout]):m.grid(pid,[a[l] for a in r],closed=l==0)
   q=len(m.connectors);weld(pid,1,[(yc+y,zc+z,-126-.38*side*y)for y in [-30,0,30] for z in [-35,0,35] if y or z],23)
   assert len(m.connectors)-q>=6
  platen(-650,650,344,586);mass=90.
 print(label,len(m.nodes),len(m.connectors),len(m.fixed),flush=True)
 d=base/'out'/'decks'/label
 if d.exists():raise FileExistsError(d)
 return m.write(d,mass=mass,velocity=vel,end_time=60.05,wall_friction=0.)
