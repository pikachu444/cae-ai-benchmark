"""Phase 02. Rebuild from the private Phase02 cache, after the initial source build.
From Phase02 run ./runpy structures_v1/src/make.py [case number ...]. Units: mm.
"""
from pathlib import Path as P
import os,sys,math,itertools,json,csv,zipfile,hashlib,zlib,pickle,base64,collections,time,configparser
import numpy as np
root=P(__file__).resolve().parents[2];os.chdir(root)
out=root/'structures_v1'
exec((root/'src/cad.py').read_text().split('model=sys.argv')[0])
from OCP.gp import gp_Pnt,gp_Dir,gp_Vec,gp_Ax2
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder,BRepPrimAPI_MakePrism
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace,BRepBuilderAPI_MakePolygon
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut,BRepAlgoAPI_Fuse,BRepAlgoAPI_Common
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.STEPControl import STEPControl_Writer,STEPControl_Reader,STEPControl_AsIs
from OCP.IFSelect import IFSelect_RetDone
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.TopAbs import TopAbs_EDGE
from OCP.BRep import BRep_Builder
from OCP.TopoDS import TopoDS_Compound
from OCP.BRepBndLib import BRepBndLib
from OCP.Bnd import Bnd_Box
V=lambda a:np.array(a,dtype='d')
X,Y,Z=np.eye(3);O=V([0,0,0]);pi=math.pi
def unit(a):return a/np.linalg.norm(a)
def vol(s):
 p=GProp_GProps();BRepGProp.VolumeProperties_s(s,p);return p.Mass()
def polygon(pts):
 t=BRepBuilderAPI_MakePolygon()
 for p in pts:t.Add(gp_Pnt(*p))
 t.Close();return t.Wire()
def prism(pts,vec,holes=()):
 t=BRepBuilderAPI_MakeFace(polygon(pts))
 for h in holes:t.Add(polygon(h[::-1]))
 return BRepPrimAPI_MakePrism(t.Face(),gp_Vec(*vec)).Shape()
def rect(a,b,r=0,n=1):
 a,b=a*.5,b*.5
 if not r:return V([[-a,-b],[a,-b],[a,b],[-a,b]])
 return V([(i*(a-r)+r*math.cos(t),j*(b-r)+r*math.sin(t)) for k,(i,j) in enumerate([(1,1),(-1,1),(-1,-1),(1,-1)]) for t in np.linspace(k*pi/2,(k+1)*pi/2,n+1)])
def profile(a,b,outer,inner=None,up=Z):
 a,b=V(a),V(b);u=unit(b-a)
 if abs(u@up)>.999:up=Y
 i=unit(np.cross(up,u));j=np.cross(u,i)
 to=lambda poly:[a+i*x+j*y for x,y in poly]
 return prism(to(outer),b-a,[to(inner)] if inner is not None else [])
def beam(a,b,w,h,t=0,r=0,up=Z,n=1):
 return profile(a,b,rect(w,h,r,n),rect(w-2*t,h-2*t,max(0,r-t),n) if t else None,up)
def plate(x,y,z,l,w,h,r=0,t=0):
 return beam([x,y,z],[x,y,z+h],l,w,t,r,Y,4)
def cyl(c,d,r,h):
 return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*c),gp_Dir(*d)),r,h).Shape()
def cut(a,b):
 t=BRepAlgoAPI_Cut(a,b);t.SimplifyResult(True,True);return t.Shape()
def fuse(a,b):
 t=BRepAlgoAPI_Fuse(a,b);t.SimplifyResult(True,True);return t.Shape()
def ring(c,d,r,ri,h):
 return cut(cyl(c,d,r,h),cyl(V(c)-d,d,ri,h+2))
def hexhead(c,d,r,h):
 return profile(c,V(c)+d*h,[(r*math.cos(a*pi/3),r*math.sin(a*pi/3)) for a in range(6)])
def bb(s):
 b=Bnd_Box();BRepBndLib.Add_s(s,b,False);return V(b.CornerMin().Coord()),V(b.CornerMax().Coord())
# stage C = unchanged context, A = stock only, B = new variant.
def part(name,s,color='copper',shift=O,stage='B',detail=False):
 solids=list(subs(s,TopAbs_SOLID))
 assert len(solids)==1 and BRepCheck_Analyzer(s).IsValid(),(name,len(solids))
 v=vol(s);assert v>1e-7,(name,v)
 vv,ff=triang(s,.044 if cid!=7 else .01)
 comps.append((stage,name,s,v,bb(s)))
 pieces.append((stage,name,color,shift,detail,vv,ff,'CAD'))
 return s
def geom(stage,name,col,shift,v,f,mode=False,tag='reference'):
 pieces.append((stage,name,col,shift,mode,v,f,tag))
def source(t):
 f=(root/'candidates_06_07' if t=='06' else root)/'build'/(t+'.pkl')
 return pickle.load(f.open('rb'))
def car(t):
 global stock
 stock=source('%02d'%t)[0]
 for g,name,v,f,_,m in stock:
  num=m['id']-2000000
  stage='C';color='steel';hide=False
  if t==1:
   hide=num==168
   if num in [177,178,179]:color='blue'
   if num in [39,40,57,416,417]:color='mid'
  if t==2:
   hide=num in [3,83,126,129]
   if num in [121,122,138,142]:stage='A';color='blue'
   if num==132:color='mid'
  if t==3:
   hide=num not in [320,806,532,533,537,525,534,536,538,539,544,545,547,541,542,566,822,823,826,827,973]
   if num in [532,533,537,540,543]:stage='A';color='blue'
   elif num in [533,537]:color='navy'
   elif g=='프레임·보강판':color='mid'
  if t==5:
   hide=g=='외장 패널' or num in [83,126,129] or ('firewalltray' in name.lower() and v[:,2].max()>840)
   if g in ['서브프레임','상부 프레임']:color='mid'
   if num in [341,380,41,174]:color='blue'
  geom(stage,g+' · '+str(m['id']),color,O,v,f,hide,'FE')
def one():
 # Front insert between stock front bracket and first internal reinforcement
 car(1)
 # Pressed hat sections, return lips. Segmented between diaphragms.
 a,b=-496.,-397.; y,z=460.5,465.5
 for i,x in enumerate([a,a+32,a+64,b-2]):
  s=profile([x,y,z],[x+2,y,z],rect(48,84,8))
  s=cut(s,cyl([x-1,y,z],X,15,5))
  part(f'횡격판 {i+1}',s,'teal',[0,32,32+i*5])
 for i,(start,end) in enumerate([(a+2,a+32),(a+34,a+64),(a+66,b-2)]):
  pts=[(-23,-37),(-9,-37),(-9,-20),(9,-20),(9,20),(-9,20),(-9,37),(-23,37),(-23,35),(-11,35),(-11,18),(7,18),(7,-18),(-11,-18),(-11,-35),(-23,-35)]
  part(f'주름형 연결 웹 {i+1}',profile([start,y,z],[end,y,z],pts),'copper',[0,80,0])
 # two longitudinal cap strips joining 4 diaphragm edges
 for i,k in enumerate([-1,1]):
  part('길이 방향 접합 띠 '+str(i+1),beam([a,y+25*k,z],[b,y+25*k,z],2,67),'gold',[0,120 if k>0 else -60,0])
def two():
 car(2)
 for sign in (-1,1):
  y=sign*479;z=465;name='좌' if sign==1 else '우'
  for i,(a,b,w,h) in enumerate([(-325,-239,75,89),(-233,-159,65,77)]):
   st=3
   base=[a,y,z];end=[b,y,z]
   s=beam(base,end,w,h,st,11)
   s=fuse(s,beam(base,end,2.6,h-2*st))
   s=fuse(s,beam(base,end,w-2*st,2.6))
   part(name+'측 '+['후방 4셀 압출재','전방 4셀 압출재'][i],s,['teal','copper'][i],[0,sign*(40+i*65),0])
  for j,(x,l,w,h) in enumerate([(-332,7,79,98),(-239,6,87,100),(-159,40,78,97)]):
   flange=profile([x,y,z],[x+l,y,z],rect(w,h,9,3),rect(45,56,8,2))
   if j==2:
    def limit(a):return (-132-.40*a if sign==1 else min(-132+.40*a,-127))
    wedge=prism([[xx,y+yy,z-64] for xx,yy in [(limit(-48),-48),(limit(48),48),(-85,48),(-85,-48)]],Z*128)
    flange=cut(flange,wedge)
   part(name+'측 '+['차체 연결판','중간 하중 분배판','빔 연결판'][j],flange,'gold',[0,sign*55,38])
def three():
 car(3)
 # planar truss with two chord runs and 6 separate gusseted bays
 x0,x1=-2148.,-1276.;length=x1-x0
 def p(u,h):return V([x0+u*length,793+12*u,418+238*u+h])
 # use the normal to a tilted median plane, ensuring every profile terminates on its neighbour
 def strip(poly,th):
  return prism([p(u,h)-Y*th/2 for u,h in poly],Y*th)
 top=[18,58,100,139,120,71,18]
 low=[-18,-44,-62,-70,-58,-33,-18]
 # split actual members at end brackets using skew-cut profile
 def at(ar,u):return float(np.interp(u,np.arange(7)/6,ar))
 for k,(ar,c) in enumerate([(low,'teal'),(top,'copper')]):
  pts=[(i/6,a) for i,a in enumerate(ar)]
  a=strip([(u,h+13) for u,h in pts]+[(u,h-13) for u,h in pts[::-1]],24)
  b=strip([(u,h+10) for u,h in pts]+[(u,h-10) for u,h in pts[::-1]],18)
  s=cut(a,b)
  part(['하부 성형 중공 빔','상부 성형 중공 빔'][k],s,c,[0,50,k*42-21])
 for i,u in enumerate([0,1]):
  h=.007*(2*i-1)
  part('빔 끝단 연결슈',strip([(u,-34),(u+h,-34),(u+h,34),(u,34)],22),'teal',[0,28,0])
 # Foam block keyed to the upper beam, replacing the original pad and foam bracket
 us=[.10,1/6,.30]
 pad=strip([(u,at(top,u)+t) for u,t in zip(us,[37,56,34])]+[(u,at(top,u)+13) for u in us[::-1]],31)
 part('상부 빔 맞춤 폼 패드',pad,'pale',[0,45,97])
 points=[(.12,0),(.23,1),(.37,0),(.5,1),(.63,0),(.77,1),(.88,0)]
 for i,((u,k),(v,m)) in enumerate(zip(points,points[1:])):
  # overlap ends intentionally before trimming against full chord envelopes
  h1=at([low,top][k],u);h2=at([low,top][m],v)
  s=strip([(u,h1),(u+.027,h1),(v,h2),(v-.027,h2)],16)
  for ar in [low,top]:
   pts=[(j/6,h) for j,h in enumerate(ar)]
   s=cut(s,strip([(a,h+13) for a,h in pts]+[(a,h-13) for a,h in pts[::-1]],40))
  part('사선 연결재 '+str(i+1),s,'gold',[0,120,0])

def four():
 # copies of the same external module geometry, not an electrical schematic
 parts=source('free')
 groups=json.load(open('build/free.json'))
 for i,(n,v,f) in enumerate(parts):
  g=groups['parts'][i]['g'];name=groups['groups'][g]
  if g==3 and len(f)>10000:continue
  v=v[:,[0,2,1]].copy();v[:,1]*=-1
  c=['cell','brass','ink','mid','steel','steel','gold','mid'][g]
  for typ,x in [('A',0),('B',-109),('B',109)]:
   geom(typ,name,c,O,v,f,g==4,'module'+str(x))
 y=-9.5
 # side beams and end beams meet at the corners. Extruded structural tray.
 part('하부 보호판',plate(0,y,-99,454,218,4,10),'navy',[0,0,-55])
 for k in [-1,1]:
  part('측면 폐단면 레일',beam([k*219.5,y-109,-56],[k*219.5,y+109,-56],15,78,2,3),'copper',[k*34,0,0])
  part('끝단 가로보',beam([-212,y+k*102,-66],[212,y+k*102,-66],14,58,2,2),'teal',[0,k*33,0])
  for i in [-1,0,1]:
   x=243*k;u=y+i*86
   s=plate(x,u,-95,32,35,9,6)
   s=cut(s,cyl([x,u,-97],Z,6,15))
   part('차체 체결 귀',s,'gold',[k*34,0,0])
  for u in [65.9,-65.9]:
   part('모듈 착좌부',plate(k*109,u,-95,181,17,5.43,3),'teal',[0,0,-25])
 part('두 모듈 사이 격벽',beam([0,y-95,-52],[0,y+95,-52],10,86,1.6,2),'gold',[0,0,43])
 for x in [-219.5,219.5]:
  for u in [-84,-35,15,65]:
   part('레일 측면 리브',plate(x,u,-17,14,9,10,2),'gold',[np.sign(x)*34,0,0])
def five():
 car(5)
 # tower caps and removable, triangulated tie bar, lowered central node
 for sign in [-1,1]:
  c=V([-816,sign*564,870])
  s=ring(c,Z,50,35,6)
  for th in [0,2*pi/3,4*pi/3]:
   u=c+V([42*math.cos(th),42*math.sin(th),0])
   s=cut(s,cyl(u-Z,Z,4,12))
   part('캡 볼트 머리',hexhead(u+6*Z,Z,6.7,6),'gold',[0,0,95])
   height=([11.8,7.8,5.2] if sign==-1 else [14.5,5.6,7.3])[round(th*1.5/pi)]
   part('캡 지지 다리',ring(u-height*Z,Z,7,4,height),'teal',[0,0,40])
  part('타워 마운트 링',s,'teal',[0,0,61])
  part('바깥 접합 슈',plate(-778,sign*547,876,35,19,8,3),'gold',[0,0,85])
  def pt(x,y,z=884):return V([x,y*sign,z])
  u=pt(-776,536);v=pt(-626,380);w=pt(-626,0)
  ar=[(-791,542),(-763,558),(-633,393),(-633,0),(-676,0),(-676,377)]
  poly=[pt(a,b) for a,b in ar]
  part('전방 우회 크로스바',prism(poly,Z*11),'copper',[0,0,119])
  # diagonals end at the upper surface of the crossbar
  part('후방 삼각 버팀대',beam(pt(-761,531,900),pt(-654,19,900),21,10,2,3),'teal',[0,0,144])
 part('중앙 체결판',plate(-654.5,0,876,43,146,8,6),'gold',[0,0,90])
def six():
 original=source('06')[0]
 for g,n,v,f,e,r in original:
  geom('C' if n=='Carrier' else 'A',g,'mid' if n=='Carrier' else 'blue',O,v,f,False,'GDA')
 # exterior rim and holes recovered on the cover's mating face
 t=f[np.max(np.abs(v[f,1]+60),1)<.0001]
 e=collections.Counter(tuple(sorted([a,b])) for x in t for a,b in zip(x,np.roll(x,1)))
 d=collections.defaultdict(set)
 for (a,b),n in e.items():
  if n==1:d[a].add(b);d[b].add(a)
 loops=[]
 while d:
  ids=[min(d)];last=None
  while True:
   j=ids[-1];n=min(d.pop(j)-({last} if last is not None else set()));last=j
   if n==ids[0]:break
   ids.append(n)
  loops.append(v[ids][:,[0,2]].astype('d'))
 loops.sort(key=len,reverse=True)
 assert len(loops)==12
 poly=loops[0]
 base=prism([[x,-60,z] for x,z in poly],-Y*7)
 pts=[]
 for l in loops[2:]:
  x,z=(l.min(0)+l.max(0))/2
  p=V([x,-60,z]);pts.append(p)
  base=cut(base,cyl(p+Y,-Y,4.5,10))
 # domed wall with open inner cavity and a central inspection aperture
 base=cut(base,cyl([0,-59,0],-Y,71,10))
 part('기존 윤곽의 체결 플랜지',base,'teal',[0,-13,0])
 part('중공 커버 벽',ring([0,-67,0],-Y,77,71,35),'copper',[0,-38,0])
 part('커버 전면판',ring([0,-102,0],-Y,77,24,6),'copper',[0,-38,0])
 part('점검구 보스',ring([0,-108,0],-Y,30,24,12),'teal',[0,-58,0])
 part('분리식 점검 캡',cyl([0,-120,0],-Y,30,5),'gold',[0,-95,0])
 part('캡 육각부',hexhead([0,-125,0],-Y,17,7),'gold',[0,-95,0])
 for p in pts:
  u=p.copy();u[1]=0;u=unit(u)
  part('플랜지 체결부',hexhead(p-Y*7,-Y,7.7,6),'gold',[0,-27,0])
  perp=np.cross(u,Y)
  side=[u*x-Y*y-2*perp for x,y in [(30,108),(76,108),(76,111),(30,119)]]
  part('전면 방사 리브',prism(side,4*perp),'gold',[0,-52,0])
  # outside buttress, trim against cylinder to match its radius
  far=min(93,np.linalg.norm(p[[0,2]])-10)
  strut=prism([u*x-Y*y-3*perp for x,y in [(75,67),(far,67),(77,102),(75,102)]],6*perp)
  part('외주 삼각 리브',cut(strut,cyl([0,-66,0],-Y,77,40)),'copper',[0,-26,0])
def seven():
 # STAMP projected footprints + assumed elevations. Sparse bump arrays for review.
 cfg=configparser.ConfigParser();cfg.read('candidates_06_07/raw/sys_multigpu_wl_stress.cfg')
 c=cfg['chiplets']
 data=list(zip(*[list(map(float,c[q].split(','))) for q in ('x','y','widths','heights','powers')]))
 assert len(data)==6
 def shared(name,s,col):part(name,s,col,O,'C')
 shared('패키지 기판',plate(25,25,0,58,58,1.15,1.5),'pcb')
 shared('실리콘 인터포저',plate(25,25,2.15,50,50,.65,.35),'mid')
 for x,y in itertools.product(np.linspace(2,48,8),repeat=2):
  shared('C4 접속부 · 간략 배열',cyl([x,y,1.15],Z,.50,1.0),'brass')
 for i,(x,y,w,h,p) in enumerate(data):
  shared('접합층 '+str(i+1),plate(x,y,2.8,w-.12,h-.12,.18,.18),'brass')
  shared(str(int(p))+' W 다이',plate(x,y,2.98,w,h,.85,.2),{20:'chip',295:'blue',105:'navy'}[int(p)])
  if p==20:
   for j in range(3):
    part('메모리 적층 접합부',plate(x,y,3.83+j*.62,w-.2,h-.2,.10,.15),'gold',[0,0,1+j*1.8])
    part('추가 메모리 다이',plate(x,y,3.93+j*.62,w,h,.52,.2),'teal',[0,0,1+j*1.8])
  else:
   part('열전달 패드',plate(x,y,3.83,w-1,h-1,.47,.35),'pale',[0,0,1.2])
   part('개별 구리 히트스프레더',plate(x,y,4.30,w-.4,h-.4,1.39,.60),'copper',[0,0,2.7])
  part('상부 열전달층',plate(x,y,5.69,w-1.4,h-1.4,.31,.32),'pale',[0,0,7],detail=True)
 part('기판 휨 억제 프레임',plate(25,25,1.15,56.8,56.8,4.85,2.5,2.7),'gold',[0,0,8.5])
 part('공통 열확산 덮개',plate(25,25,6,56.8,56.8,1.8,2.5),'copper',[0,0,13],detail=True)
 for i in range(15):
  part('방열 핀',plate(25,1.9+3.3*i,7.8,50.5,1.35,6,.42),'teal',[0,0,13],detail=True)
def eight():
 # Framework rear cover and bezel, display subassembly only
 groups=json.load(open('build/fw.json'))['parts']
 for i,(name,v,f) in enumerate(source('fw'),1):
  if i<93:continue
  v=v[:,[0,2,1]].copy();v[:,1]*=-1
  g=groups[i-1]['g']
  geom('A' if i in [93,105] else 'C',('알루미늄 외판' if i in [93,105] else ('힌지' if g==7 else '화면·베젤'))+' · '+str(i),'blue' if g==5 else ('ink' if g==6 else 'steel'),O,v,f,False,'display')
 # x +/-148, y -229..0. Design envelope on display back from Z=4.6.
 z=4.6
 part('하부 힌지 연결 보',plate(0,-10,z,292,17,3.4,3),'copper',[0,12,10])
 for k in [-1,1]:
  part('힌지 하중 분배 슈',plate(k*131,-36,z,30,35,3.4,2),'teal',[24*k,8,14])
  part('측면 스트링거',plate(k*141,-136,z,10,165,3.4,1.2),'copper',[20*k,0,14])
  for q in [122,139]:
   part('접합 패드',plate(q*k,-10,4.1,11,10,.5,1),'gold',[0,0,3])
 part('상부 테두리',plate(0,-222.5,z,292,8,3.4,3),'copper',[0,-20,14])
 for k in [-1,1]:
  # continuous triangular openings in symmetric half-web
  pts=[(3,-24),(116,-24),(116,-53.5),(136,-53.5),(136,-218.5),(3,-218.5)]
  apert=[[(8,-31),(103,-31),(8,-101)],[(12,-110),(111,-38),(111,-59),(129,-59),(129,-110)],[(12,-116),(129,-116),(129,-206)],[(8,-121),(124,-212),(8,-212)]]
  def platepoly(points):return [V([a*k,b,z]) for a,b in points]
  # normalize winding
  def winding(poly):
   u=np.array(poly);return np.sign(np.sum(u[:,0]*np.roll(u[:,1],-1)-u[:,1]*np.roll(u[:,0],-1)))
  s=prism(platepoly(pts),Z*3.4,[platepoly(ar if winding(ar)==winding(pts) else ar[::-1]) for ar in apert])
  part('대각 개구 전단 프레임',s,'teal',[k*8,0,22])
 part('중앙 종재',plate(0,-118.5,z,6,200,3.4),'gold',[0,0,22])
 part('분리형 후면 스킨',plate(0,-114.5,8,295,227,.9,8),'mid',[0,0,62],detail=True)

def export(key):
 # retain individual solids with an index and round-trip checks
 d=out/'step';path=d/(key+'.step')
 co=TopoDS_Compound();b=BRep_Builder();b.MakeCompound(co)
 rows=[]
 for i,(stage,n,s,v,(lo,hi)) in enumerate(comps):
  b.Add(co,s);rows.append([i+1,stage,n,v,*lo,*hi])
 with (d/(key+'.csv')).open('w',encoding='utf-8-sig') as w:csv.writer(w).writerows([['order','stage','name','volume_mm3','xmin','ymin','zmin','xmax','ymax','zmax'],*rows])
 w=STEPControl_Writer();assert w.Transfer(co,STEPControl_AsIs)==IFSelect_RetDone
 assert w.Write(str(path))==IFSelect_RetDone
 rr=STEPControl_Reader();assert rr.ReadFile(str(path))==IFSelect_RetDone and rr.TransferRoots()
 sol=list(subs(rr.OneShape(),TopAbs_SOLID))
 assert len(sol)==len(comps),(len(sol),len(comps))
 errs=[]
 for j,k in enumerate(sol):
  assert BRepCheck_Analyzer(k).IsValid(),(key,j+1,comps[j][1])
  errs.append(abs(vol(k)-comps[j][3])/comps[j][3])
 assert max(errs)<1.e-4,max(errs)
 # common volume of NEW parts only, AABB-rejected pairs skipped
 ov=[];count=0
 for i,(_,n,s,va,(a,b)) in enumerate(comps):
  for j in range(i):
   _,m,t,vb,(c,d)=comps[j]
   if np.min(np.minimum(b,d)-np.maximum(a,c))<1e-5:continue
   count+=1
   cm=BRepAlgoAPI_Common(s,t)
   if not cm.IsDone():ov.append([i+1,n,j+1,m,'failed']);continue
   v=vol(cm.Shape())
   if v>1e-5:ov.append([i+1,n,j+1,m,round(v,5)])
 print('VERIFIED',key,len(sol),'solids',len(ov),'overlaps',ov[:5],flush=True)
 (out/'work'/(key+'.check.json')).write_text(json.dumps(dict(solids=len(sol),max_rel_vol=max(errs),new_pairs_tested=count,overlap=ov),ensure_ascii=False))
def pack(key):
 # strip FE node / material metadata. Coordinates quantized only for the browser
 rows=[];raw=bytearray();seen={}
 for stage,name,color,shift,det,v,f,tag in pieces:
  p=np.array(v,dtype='d');lo=p.min(0);hi=p.max(0);dims=hi-lo
  p=np.round((p-lo)/np.maximum(dims,1e-9)*65535).astype('<u2')
  ff=np.asarray(f,dtype='<u2' if len(v)<65536 else '<u4')
  payload=p.tobytes()+bytes((-p.nbytes)%4)+ff.tobytes()
  h=hashlib.sha256(payload).digest()
  if h not in seen:seen[h]=len(raw);raw+=payload;raw+=bytes((-len(raw))%4)
  rows.append([stage,name,color,list(map(float,shift)),bool(det),lo.round(6).tolist(),dims.round(6).tolist(),len(p),len(f),seen[h],tag])
 data={'list':rows,'bin':base64.b64encode(zlib.compress(raw,6)).decode()}
 (out/'work'/(key+'.scene')).write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':
 for cid in (map(int,sys.argv[1:]) if len(sys.argv)>1 else range(1,9)):
  pieces=[];comps=[];key='%02d'%cid
  try:
   [one,two,three,four,five,six,seven,eight][cid-1]()
   pack(key);export(key)
  except Exception as ex:
   import traceback
   traceback.print_exc()
   print('FAIL',key,flush=True)
