from pathlib import Path
from sims import qc
import numpy as np,io,json,base64,hashlib
from vtkmodules.vtkIOLegacy import vtkUnstructuredGridReader
from vtkmodules.util.numpy_support import vtk_to_numpy as arr
d=Path('C:/SourceCodes/CAE-AI-Benchmark/Phase02/pilot_010209')/label
if label=='D02A0':d=d/'audit_v1'
m=json.loads((d/(label+'.json')).read_bytes())
assert hashlib.sha256((d/(label+'.k')).read_bytes()).hexdigest()==expected
h=np.loadtxt(d/'history.csv',skiprows=1,delimiter=',')
raw=qc.read_history(d/(label+'T01.csv'))
dz=np.array([r[f"DATABASE_HISTORY_NODE {m['impactor_node']} DZ"]for r in raw])
n=m['nodes'];e=m['elements'];part=np.array(m['part_id']);imp=m['impactor_node']-1
U=[];T=[];err=[]
for p in sorted(d.glob('*.vtk')):
 r=vtkUnstructuredGridReader()
 r.SetFileName(str(p));r.ReadAllScalarsOn();r.ReadAllVectorsOn();r.ReadAllTensorsOn();r.Update()
 assert not r.GetErrorCode()
 g=r.GetOutput();pts=g.GetPointData();c=g.GetCellData()
 nid=arr(pts.GetArray('NODE_ID')).ravel();eid=arr(c.GetArray('ELEMENT_ID')).ravel()
 j=np.where((nid>0)&(nid<=n))[0];j=j[np.argsort(nid[j])]
 assert np.array_equal(nid[j],np.arange(1,n+1))
 a=arr(c.GetArray('PART_ID')).ravel()
 ix=np.flatnonzero((eid>0)&(eid<=e)&np.isin(a,np.unique(part)))
 ix=ix[np.argsort(eid[ix])]
 assert np.array_equal(eid[ix],np.arange(1,e+1)),(e,len(ix),np.unique(a))
 assert np.array_equal(a[ix],part)
 assert np.all(arr(c.GetArray('EROSION_STATUS')).ravel()[ix[part!=2]]==1)
 t=arr(g.GetFieldData().GetArray('TIME')).item()
 u=arr(pts.GetArray('Displacement'))[j].copy()
 coords=arr(g.GetPoints().GetData())[j]
 if not T:xyz=coords.copy()
 err.append(np.max(np.abs(coords-xyz-u)))
 T.append(t);U.append(u)
U=np.array(U);T=np.array(T)
if len(T)==14:
 assert abs(T[-1]-6.05)<.005
 T=T[:13];U=U[:13]
assert np.allclose(T,np.arange(13)*.5,atol=.005) and np.isfinite(U).all() and np.isfinite(h).all()
de=np.max(np.abs(np.interp(T,h[:,0],dz)-U[:,imp,2]))
assert de<.1 and max(err)<.01,(de,max(err))
assert np.allclose(h[:,0],np.arange(len(h))*.05,atol=.003)
out=io.BytesIO()
np.savez_compressed(out,xyz=xyz[:imp],u=U[:,:imp],time=T,h=h,dz=dz,travel_diff_mm=de,xyz_diff_mm=max(err),native_csv=(d/(label+'T01.csv')).read_bytes())
print(base64.b64encode(out.getvalue()).decode())
