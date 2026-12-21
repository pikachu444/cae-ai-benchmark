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
m.out=BASE/'out'/'phone'
def begin(k):
 m.cid=k;m.comps=[];m.pieces=[]
def phone(arch,spacing=100,w=4.0,t=2.):
 # XY hard points and the outer planar face Z=-4.55 in PINE64 manufacturer coordinates.
 begin(9)
 a=spacing/2;l=a-7.;y0=-10.;start=-4.95-t
 W= w if arch in ('A','C') else (l*w+5*(11-w/2))/(l-13)
 assert 2.0<=W<=9.5 and a<=53 and 1<=t<=3
 s=plate(0,y0,start,28,26,t,1)
 for j in [-1,1]:
  if arch in ('A','C'):
   s=fuse(s,plate(j*25,y0,start,w,2*l,t))
   for h in ([0] if arch=='C' else [-1,1]):
    s=fuse(s,plate(j*(14+(11-w/2)/2),y0+7*h,start,11-w/2,(10 if arch=='C' else 5),t))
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
 part('단일 중앙 가로보' if arch=='C' else '평행 레일과 이중 가로보' if arch in ('A','C') else '네 갈래 사선 지지대',s,'teal' if arch in ('A','C') else 'copper',[0,0,-16])
 return W
