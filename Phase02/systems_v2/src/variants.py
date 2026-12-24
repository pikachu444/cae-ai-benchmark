"""09, 10 concept assemblies. Build geometries only. Run from Phase02 via ./runpy systems_v2/src/variants.py."""
import os,sys,itertools,json,csv,hashlib
from pathlib import Path
from math import pi,cos,sin
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE.parent/'structures_v1/src'))
import make as m
import numpy as np
from make import V,Z,X,Y,plate,prism,cut,fuse,ring,vol,cyl,bb,part
from OCP.TopoDS import TopoDS_Shape
from OCP.BRepTools import BRepTools
from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
m.out=BASE
def begin(k):
 m.cid=k;m.comps=[];m.pieces=[]
def phone(arch,spacing=100,w=4.0,t=2.):
 # XY hard points and the outer planar face Z=-4.55 in PINE64 manufacturer coordinates.
 begin(9)
 a=spacing/2;l=a-7.;y0=-10.;start=-4.95-t
 W= w if arch=='A' else (l*w+5*(11-w/2))/(l-13)
 assert 2.0<=W<=9.5 and a<=53 and 1<=t<=3
 s=plate(0,y0,start,28,26,t,1)
 for j in [-1,1]:
  if arch=='A':
   s=fuse(s,plate(j*25,y0,start,w,2*l,t))
   for h in [-1,1]:
    s=fuse(s,plate(j*(14+(11-w/2)/2),y0+7*h,start,11-w/2,5,t))
  for h in [-1,1]:
   if arch=='B':
    ps=[[j*8.3-W/2,y0+h*13,start],[j*8.3+W/2,y0+h*13,start],[j*25+W/2,y0+h*l,start],[j*25-W/2,y0+h*l,start]]
    s=fuse(s,prism(ps,Z*t))
   s=fuse(s,plate(25*j,y0+a*h,start,12,14,t,1))
   part('뒤판 접합 패드',plate(25*j,y0+a*h,-4.95,12,14,.40,1),'gold',[0,0,-6])
   center=V([j*8.5,y0+h*7.5,start])
   s=cut(s,cyl(center-Z,Z,2.3,t+2))
   br=fuse(ring(center,Z,2.30,1.5,t),ring(center-.8*Z,Z,3.1,1.5,.8))
   part('플랜지형 부시 · 내경 3 mm',br,'brass',[0,0,-29])
 s=cut(s,plate(0,y0,start-1,8,13,t+2,2))
 part('평행 레일과 이중 가로보' if arch=='A' else '네 갈래 사선 지지대',s,'teal' if arch=='A' else 'copper',[0,0,-16])
 return W
def hat(h,t,span):
 # Extrude a bent sheet along x/y. Piecewise straight bends approximated by 8 chords per quarter.
 r=1.6
 half=10
 def side(d):
  q=[(0,-h+d)]
  for i in range(1,10):
   a=-pi/2+(i-1)*pi/16
   q.append((half+(r+t-d)*cos(a),-h+r+t+(r+t-d)*sin(a)))
  for i in range(9):
   a=pi-i*pi/16
   q.append((half+2*r+t+(r+d)*cos(a),-r-t+(r+d)*sin(a)))
  q.append((span/2,-t+d));return q
 def mirror(q):return [(-x,z) for x,z in q[:0:-1]]+q[1:]
 return np.array(mirror(side(0))+mirror(side(t))[::-1])
def area(p):
 x,y=p.T;return .5*abs(np.sum(x*np.roll(y,1)-y*np.roll(x,1)))
def tub(arch,h=10,t=1.,span=44.):
 begin(10)
 if arch=='B':
  span=span+area(hat(h,t,span))*(410/360-1)/t
 assert 0<15-h and span<58 and h>3.2+2*t
 pts=hat(h,t,span)
 for i,k in enumerate([-1,1]):
  if arch=='A':
   p=[[95,250+k*140+x,z] for x,z in pts];vec=X*410
  else:
   p=[[300+k*190+x,70,z] for x,z in pts];vec=Y*360
  part(('좌우' if arch=='A' else '앞뒤')+' 연결 보 '+str(1+i),prism(p,vec),'teal' if arch=='A' else 'copper',[0,0,-130])
 return span
def run():
 ref=TopoDS_Shape()
 BRepTools.Read_s(ref,str(BASE/'work/BATTT-CASE.brep'),BRep_Builder())
 assert m.BRepCheck_Analyzer(ref).IsValid()
 # Four feet, lowest point Z=-15. All sheet flanges must land on a rectangular planar field.
 PADS=[]
 for x in [65,535]:
  for y in [65,435]:PADS.append(cyl([x,y,-15],Z,15,15))
 rows=[]
 for k,grid in [('09',([100,94,106],[4.,3.3,4.6],[2.,1.6,2.4])),('10',([10,8,11],[1.,.8,1.2],[44.,42.,46.]))]:
  for idx,args in enumerate(itertools.product(*grid)):
   totals=[]
   for typ in 'AB':
    d=(phone if k=='09' else tub)(typ,*args)
    v=sum(e[3] for e in m.comps);totals.append(v)
    if k=='09':
     for _,name,s,va,(lo,hi) in m.comps:
      if '패드' in name:
       assert hi[2]<-4.54999 and lo[0]>-32.3 and hi[0]<32.3 and lo[1]>-71 and hi[1]<52
       if args[1:]==(4.,2.):
        cm=BRepAlgoAPI_Common(s,ref)
        assert cm.IsDone() and abs(vol(cm.Shape()))<1.e-6
        dist=BRepExtrema_DistShapeShape(s,ref);assert dist.IsDone() and dist.Value()<1.e-5
      else:assert hi[2]<-4.9
     gap=round(4.55+min(e[4][0][2] for e in m.comps),2)
    else:
     for _,n,s,va,(lo,hi) in m.comps:
      assert lo[0]>40 and hi[0]<560 and lo[1]>40 and hi[1]<460 and hi[2]<1e-5 and lo[2]>-15
      for foot in PADS:
       c,dd=bb(foot);assert np.min(np.minimum(hi,dd)-np.maximum(lo,c))<=0
     gap=15-args[0]
    if idx==0:
     key=k+typ;m.export(key);m.pack(key)
     assert json.loads((BASE/f'work/{key}.check.json').read_text())['overlap']==[]
    rows.append([k,idx,typ,*args,round(d,6),len(m.comps),round(v,6),round(abs(gap),3),'geometry_only'])
   assert abs(totals[0]-totals[1])<1.e-5,(args,totals)
   print('matched',k,idx,args,*totals,flush=True)
 with open(BASE/'work/pair_grid.csv','w',encoding='utf-8-sig') as f:
  csv.writer(f).writerows([['id','pair','variant','span09_or_height10','width09_or_gauge10','gauge09_or_width10','actual_x_width09_or_width10','solids','volume_mm3','protrusion09_or_floor_clearance10','stage'],*rows])
if __name__=='__main__':run()
