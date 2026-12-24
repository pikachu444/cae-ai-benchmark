from pathlib import Path as P
exec(P('src/cad.py').read_text().split('model=sys.argv')[0])
from OCP.BRepTools import BRepTools
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.BRepBndLib import BRepBndLib
from OCP.Bnd import Bnd_Box
p='structures_v1/work/options/pine.stp'
doc=TDocStd_Document(ES('XCAF'))
st=XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
reader=STEPCAFControl_Reader();reader.SetColorMode(False);reader.SetNameMode(True)
print(reader.ReadFile(p),flush=True)
assert reader.Transfer(doc)
roots=TDF_LabelSequence();st.GetFreeShapes(roots)
for nm,shape,loc in walk(roots.Value(1),TopLoc_Location(),[]):
 if nm.split('/')[-1] not in ('FRONT-METAL','BATTT-CASE','BOTTOM-CASE','TP-LENS'):continue
 v=shape.Moved(loc)
 print(nm,'valid',BRepCheck_Analyzer(v).IsValid(),flush=True)
 BRepTools.Write_s(v,'systems_v2/work/'+nm.split('/')[-1]+'.brep')
 if not nm.endswith('BATTT-CASE'):continue
 ds=[]
 for face in subs(v,TopAbs_FACE):
  prop=GProp_GProps();BRepGProp.SurfaceProperties_s(face,prop)
  b=Bnd_Box();BRepBndLib.Add_s(face,b,False);ds.append((prop.Mass(),np.round(b.CornerMin().Coord()+b.CornerMax().Coord(),3).tolist()))
 for a,b in sorted(ds,reverse=True)[:33]:print(round(a,2),b)
