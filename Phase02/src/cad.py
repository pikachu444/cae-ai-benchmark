import numpy as np,sys,pickle,zipfile,shutil,os
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString as ES
from OCP.TDF import TDF_Label
from OCP.collections import Sequence_TDF_Label as TDF_LabelSequence
from OCP.TDataStd import TDataStd_Name
from OCP.XCAFDoc import XCAFDoc_DocumentTool,XCAFDoc_ShapeTool as S
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRep import BRep_Tool
def subs(shape,kind):
 ex=TopExp_Explorer(shape,kind)
 while ex.More():
  yield ex.Current()
  ex.Next()
def triang(shape,tol):
 BRepMesh_IncrementalMesh(shape,tol,False,0.34,False)
 vs=[];fs=[];offset=0
 for raw in subs(shape,TopAbs_FACE):
  face=TopoDS.Face(raw);loc=TopLoc_Location()
  tri=BRep_Tool.Triangulation_s(face,loc)
  if not tri:continue
  t=loc.Transformation()
  v=np.array([tri.Node(i+1).Transformed(t).Coord() for i in range(tri.NbNodes())],dtype='f')
  a=np.array([tri.Triangle(i+1).Get() for i in range(tri.NbTriangles())],dtype='i').reshape(-1,3)
  if len(a)==0:continue
  if face.Orientation()==TopAbs_REVERSED:a=a[:,::-1]
  vs.append(v);fs.append(a+offset-1);offset+=len(v)
 if not fs:return
 return np.vstack(vs),np.vstack(fs)
def name(lab):
 attr=TDataStd_Name()
 if lab.FindAttribute(TDataStd_Name.GetID_s(),attr):return attr.Get().ToExtString()
 return 'unnamed'
def walk(lab,location,path):
 if S.IsReference_s(lab):
  label=TDF_Label()
  S.GetReferredShape_s(lab,label)
  yield from walk(label,location.Multiplied(S.GetLocation_s(lab)),path)
  return
 if S.IsAssembly_s(lab):
  seq=TDF_LabelSequence()
  S.GetComponents_s(lab,seq)
  for i in range(seq.Length()):yield from walk(seq.Value(i+1),location,path+[name(lab)])
 else:
  yield '/'.join(path+[name(lab)]),S.GetShape_s(lab),location
model=sys.argv[1]
p='raw/'+model+'.step'
if model=='free':
 p='build/free.step'
 with zipfile.ZipFile('raw/free.zip') as z:
  with z.open(next(n for n in z.namelist() if '6S4P' in n and n.endswith('stp'))) as f,open(p,'wb') as o:shutil.copyfileobj(f,o)
  print(z.read('LICENSE.txt')[:450])
doc=TDocStd_Document(ES('XCAF'))
st=XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
reader=STEPCAFControl_Reader();reader.SetColorMode(False);reader.SetNameMode(True)
print(reader.ReadFile(p),flush=True)
assert reader.Transfer(doc)
roots=TDF_LabelSequence();st.GetFreeShapes(roots);print('roots',roots.Length(),flush=True)
out=[];cache={}
for idx in range(roots.Length()):
 for nm,shape,loc in walk(roots.Value(idx+1),TopLoc_Location(),[]):
  if shape not in cache:
   solids=list(subs(shape,TopAbs_SOLID))
   cache[shape]=[triang(s,0.115) for s in (solids or [shape])]
  t=loc.Transformation()
  m=np.array([[t.Value(a,b) for b in [1,2,3,4]] for a in [1,2,3]])
  for g in cache[shape]:
   if g is None:continue
   v,f=g;v=(v@m[:,:3].T+m[:,3]).astype('f')
   if np.linalg.det(m[:,:3])<0:f=f[:,::-1]
   out.append((nm,v,f))
   print(len(out),len(f),*np.round(np.r_[v.min(0),v.max(0)],2),nm)
print('TOTAL',len(out),len(cache),sum(len(x[2]) for x in out),flush=True)
with open('build/'+model+'.pkl','wb') as f:pickle.dump(out,f,protocol=5)
