"""Rebuild the concept STEP solids in a new directory. Unit: mm.
Run python rebuild.py [case numbers ...] with numpy and cadquery-ocp-novtk.
01–03 and 05 use hard points from CCSA Yaris. 04 and 08 use FreeTwinEV and Framework envelopes.
06 includes a sampled flange boundary from the Altair SimLab training example.
07 uses the STAMP2.5D MultiGPU footprint table. See README for attribution and limits.
This generator does not import the original assemblies, perform FEA or run learning.
"""
from pathlib import Path as P
import sys,math,itertools,json,csv,tempfile
import numpy as np
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
def subs(shape,kind):
 ex=TopExp_Explorer(shape,kind)
 while ex.More():
  yield ex.Current()
  ex.Next()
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
 comps.append((stage,name,s,v,bb(s)))
 return s
def one():
 # Front insert between stock front bracket and first internal reinforcement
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
 # Sampled flange outline and ten mounting centres, XZ plane.
 poly=[[75.81082153320312, 82.73542785644531], [73.94268798828125, 86.7342300415039], [70.99162292480469, 90.01622009277344], [70.18103790283203, 90.86499786376953], [69.59065246582031, 91.87934875488281], [67.33545684814453, 95.220458984375], [64.0280532836914, 97.52481079101562], [60.112571716308594, 98.4829330444336], [58.930179595947266, 98.69332885742188], [57.832069396972656, 99.17961120605469], [54.39976119995117, 101.143798828125], [50.90082931518555, 102.98660278320312], [47.33955001831055, 104.70590209960938], [43.720298767089844, 106.29949951171875], [40.04750061035156, 107.7655029296875], [36.325660705566406, 109.10209655761719], [32.55931854248047, 110.30760192871094], [29.9873104095459, 112.11260223388672], [29.0, 115.09559631347656], [29.0, 117.26110076904297], [29.0, 119.42649841308594], [28.402420043945312, 121.7968978881836], [26.75251007080078, 123.60070037841797], [24.444660186767578, 124.40670013427734], [20.17523956298828, 124.78790283203125], [15.9058198928833, 125.16909790039062], [11.63640022277832, 125.55030059814453], [7.366973876953125, 125.93150329589844], [3.097553014755249, 126.31269836425781], [1.0199650526046753, 126.30120086669922], [-1.0184060335159302, 125.89929962158203], [-4.774371147155762, 124.78150177001953], [-8.530336380004883, 123.6636962890625], [-12.286299705505371, 122.5458984375], [-16.04227066040039, 121.4280014038086], [-19.798229217529297, 120.3102035522461], [-23.55419921875, 119.19239807128906], [-27.31015968322754, 118.07460021972656], [-31.066129684448242, 116.95680236816406], [-34.82209014892578, 115.83899688720703], [-38.578060150146484, 114.72109985351562], [-42.33401870727539, 113.60330200195312], [-46.089988708496094, 112.4854965209961], [-49.845951080322266, 111.3676986694336], [-53.60192108154297, 110.2499008178711], [-57.357879638671875, 109.1321029663086], [-61.11384963989258, 108.01429748535156], [-64.86981201171875, 106.89640045166016], [-68.62577819824219, 105.77860260009766], [-72.3817367553711, 104.66079711914062], [-76.13771057128906, 103.54299926757812], [-79.32684326171875, 101.99839782714844], [-81.85942840576172, 99.5199966430664], [-83.32080841064453, 97.53427124023438], [-84.78218841552734, 95.54853057861328], [-87.70496368408203, 91.57705688476562], [-89.23522186279297, 88.67012786865234], [-89.83882141113281, 85.44094848632812], [-90.00608825683594, 80.65100860595703], [-91.17051696777344, 76.30528259277344], [-94.12214660644531, 72.90982818603516], [-98.26351928710938, 71.15191650390625], [-99.06996154785156, 71.00972747802734], [-102.84719848632812, 69.59243774414062], [-105.8593978881836, 66.90862274169922], [-107.45120239257812, 63.81980895996094], [-108.0, 60.38861846923828], [-108.0, 56.35329818725586], [-108.0, 52.3179817199707], [-108.0, 48.28266906738281], [-108.0, 44.24734878540039], [-108.0, 40.212039947509766], [-108.0, 36.176719665527344], [-108.0, 32.14141082763672], [-108.0, 28.106090545654297], [-108.0, 24.07077980041504], [-108.0, 20.035459518432617], [-108.0, 16.000150680541992], [-108.0, 11.96483039855957], [-108.0, 7.929516792297363], [-108.0, 3.8942010402679443], [-108.0, -0.14111410081386566], [-108.0, -4.17642879486084], [-108.0, -8.211745262145996], [-108.0, -12.24705982208252], [-108.0, -16.282379150390625], [-108.0, -20.317689895629883], [-108.0, -24.353010177612305], [-108.0, -28.388320922851562], [-108.0, -32.423641204833984], [-108.0, -36.45895004272461], [-108.0, -40.49427032470703], [-108.0, -44.529579162597656], [-108.0, -48.56489944458008], [-108.0, -52.6002082824707], [-108.0, -56.635528564453125], [-108.0, -60.670841217041016], [-107.38860321044922, -64.28716278076172], [-105.62220001220703, -67.5014419555664], [-103.22339630126953, -70.52945709228516], [-100.82460021972656, -73.55747985839844], [-98.42577362060547, -76.58550262451172], [-96.02694702148438, -79.61351776123047], [-93.62812805175781, -82.64154052734375], [-91.22930908203125, -85.66956329345703], [-88.83049011230469, -88.69757843017578], [-86.43167114257812, -91.72560119628906], [-84.03285217285156, -94.75361633300781], [-81.63401794433594, -97.7816390991211], [-79.23519897460938, -100.80970001220703], [-77.2879867553711, -102.72229766845703], [-74.92980194091797, -104.09660339355469], [-71.27851104736328, -105.65450286865234], [-67.6272201538086, -107.21240234375], [-63.9759407043457, -108.77030181884766], [-60.324649810791016, -110.3281021118164], [-56.67335891723633, -111.88600158691406], [-53.02207946777344, -113.44390106201172], [-49.37078857421875, -115.00180053710938], [-45.71950912475586, -116.55970001220703], [-42.06821823120117, -118.11759948730469], [-39.95444107055664, -118.777099609375], [-37.75138854980469, -119.0], [-33.78084945678711, -119.0], [-29.810319900512695, -119.0], [-25.839780807495117, -119.0], [-21.869239807128906, -119.0], [-17.898700714111328, -119.0], [-13.928159713745117, -119.0], [-9.957620620727539, -119.0], [-5.987082004547119, -119.0], [-2.0165441036224365, -119.0], [1.9539949893951416, -119.0], [5.924533843994141, -119.0], [9.895072937011719, -119.0], [13.865610122680664, -119.0], [17.836149215698242, -119.0], [21.806690216064453, -119.0], [25.77722930908203, -119.0], [29.747770309448242, -119.0], [33.71831130981445, -119.0], [34.30261993408203, -118.9844970703125], [38.27191925048828, -118.67530059814453], [42.22124099731445, -118.17150115966797], [46.141029357910156, -117.47429656982422], [50.021820068359375, -116.58529663085938], [53.85424041748047, -115.50659942626953], [57.6290283203125, -114.24099731445312], [61.337059020996094, -112.79139709472656], [64.96939086914062, -111.16130065917969], [68.51722717285156, -109.35469818115234], [71.97200775146484, -107.3759994506836], [75.32539367675781, -105.22989654541016], [78.56925964355469, -102.92160034179688], [81.69579315185547, -100.45670318603516], [84.69741821289062, -97.84111785888672], [87.56690979003906, -95.08123779296875], [90.29730987548828, -92.18367767333984], [92.88202667236328, -89.15545654296875], [95.31482696533203, -86.00389099121094], [97.58982849121094, -82.73658752441406], [99.70153045654297, -79.36144256591797], [101.6447982788086, -75.8865966796875], [103.41500091552734, -72.32048034667969], [105.00789642333984, -68.67166900634766], [106.41950225830078, -64.94901275634766], [107.64649963378906, -61.161468505859375], [108.68589782714844, -57.31822967529297], [109.0, -54.708309173583984], [109.0, -50.656280517578125], [109.0, -46.604251861572266], [109.0, -42.55221939086914], [109.0, -38.50019836425781], [109.0, -34.44816970825195], [109.0, -30.39613914489746], [109.0, -26.3441104888916], [109.0, -22.292089462280273], [109.0, -18.240060806274414], [109.0, -14.188030242919922], [109.0, -10.13599967956543], [109.0, -6.083975791931152], [109.0, -2.0319480895996094], [109.0, 2.0200788974761963], [109.0, 6.072106838226318], [109.0, 10.124130249023438], [109.0, 14.176159858703613], [109.0, 18.22818946838379], [109.0, 22.28022003173828], [109.0, 26.332239151000977], [109.0, 30.38426971435547], [108.8916015625, 31.924579620361328], [108.568603515625, 33.434539794921875], [107.44550323486328, 37.092430114746094], [106.1990966796875, 40.710201263427734], [104.83100128173828, 44.28369903564453], [103.34259796142578, 47.80883026123047], [101.73580169677734, 51.281551361083984], [100.01229858398438, 54.69786834716797], [98.17414855957031, 58.05387878417969], [96.2234115600586, 61.34572982788086], [94.1623306274414, 64.56964111328125], [91.13150024414062, 67.9110336303711], [87.24424743652344, 70.20015716552734], [83.38834381103516, 72.2756118774414], [80.0927734375, 75.15914916992188], [77.52375030517578, 78.70536804199219]]
 base=prism([[x,-60,z] for x,z in poly],-Y*7)
 pts=[]
 for x,z in [[-97.0, -61.0], [97.0, 33.0], [-38.0, -106.4000015258789], [-73.0, 93.0], [-97.0, 20.0], [35.0, -108.0], [84.0, -83.0], [2.0, 114.80000305175781], [97.0, -24.0], [59.5, 87.5]]:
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
 # x, y, width, height, reference power
 data=[(32.0, 40.0, 12.0, 12.0, 105.0), (13.0, 27.0, 18.2, 18.2, 295.0), (35.0, 23.0, 18.2, 18.2, 295.0), (16.0, 42.0, 11.87, 7.75, 20.0), (18.0, 10.0, 7.75, 11.87, 20.0), (32.0, 9.0, 11.87, 7.75, 20.0)]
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
if __name__=='__main__':
 if not __debug__:raise RuntimeError('Run Python with assertions enabled')
 cases=list(dict.fromkeys(map(int,sys.argv[1:]))) or list(range(1,9))
 if not all(1<=i<=8 for i in cases):raise ValueError('Expected case numbers 1 through 8')
 out=P(tempfile.mkdtemp(prefix='CAE-8-',dir='.')).resolve()
 print('Output',out,flush=True)
 for d in ['step','work']:(out/d).mkdir()
 for cid in cases:
  comps=[]
  [one,two,three,four,five,six,seven,eight][cid-1]()
  export('%02d'%cid)
