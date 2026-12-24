from start import *
from peaks import save,get
def gaps(d):
 k=d.name;folder=d.parent.name;meta=get(d/'h3.json')
 task=cmd+'\n'+(here/'src/h3reader.py').read_text()+f"\nk={k!r};folder={folder!r};peak={meta['peak_node']};ts={meta['peak_inst_t']}\n"+r"""
m=json.loads((root/k/(k+'.json')).read_bytes())
ar=(root/k/(k+'.k')).read_text().split('*NODE\n')[1].split('*')[0].splitlines()
xyz=np.array([list(map(float,l.split()[1:4]))for l in ar if l.strip()])
n=m["impactor_node"]-1;N=m['nodes']
assert len(xyz)==N
mins=xyz[n:].min(0);maxs=xyz[n:].max(0)
start(k,folder);callback()
a=[]
for idx,t in zip(sims,times):
 ds.clear();api('ReadDatasets',idx,sc[0])
 q=next(q for q in ds if q[8]==2)
 invoke('Hyper3DReadDatasetData',[P0,U,U,U,P0],[f,*q[-3:],None])
 x,y=arrays.pop()
 assert (x[:N]==np.arange(1,N+1)).all()
 nodes=xyz[:n]+y[:n]
 mask=(nodes[:,0]>=mins[0])&(nodes[:,0]<=maxs[0])&(nodes[:,1]>=mins[1])&(nodes[:,1]<=maxs[1])
 gap=mins[2]+np.mean(y[n:N,2])-nodes[:,2]
 inside=np.flatnonzero(mask)
 i=inside[gap[inside].argmin()]
 a.append([t,gap[i],i+1,gap[peak-1],int(mask[peak-1]),*nodes[peak-1],np.ptp(y[n:N,2]),float(abs(y[n:N,:2]).max()),int((~mask).sum()),np.mean(y[n:N,2])])
api('ImportClose')
print(json.dumps([mins.tolist(),maxs.tolist(),a],default=float))
"""
 lo,hi,arr=json.loads(pc(task,wait=150).splitlines()[-1])
 a=np.array(arr);j=a[:,1].argmin();p=np.abs(a[:,0]-meta['peak_inst_t']).argmin()
 item=dict(k=k,folder=folder,mins=lo,maxs=hi,t_gap=a[j,0],min_gap_inside_mm=a[j,1],node=int(a[j,2]),t_peak_inst=a[p,0],peak_node=meta['peak_node'],peak_in=bool(a[p,4]),peak_xyz=a[p,5:8].tolist(),peak_gap=a[p,3],platen_warp_mm=a[:,8].max(),platen_slip_mm=a[:,9].max(),max_out=int(a[:,10].max()))
 (d/'gap.json').write_text(json.dumps(item,indent=1))
 np.savetxt(d/'gap.csv',a,delimiter=',',header='ms,min_midplane_gap_mm,node,peak_node_gap,peak_in,px,py,pz,rigid_zspan,rigid_xymax,out_count,tool_zdisp')
 return item
if __name__=='__main__':
 rows=[]
 for folder in ['long','tail','release','nominal']:
  for d in sorted((here/folder).glob('D*')):
   if not(d/'h3.json').exists():continue
   r=get(d/'gap.json')if(d/'gap.json').exists() else gaps(d);rows.append(r)
   print(d.name,folder,*[round(r[k],4) for k in ['min_gap_inside_mm','t_gap','node','peak_gap','peak_in','platen_warp_mm','platen_slip_mm','max_out']],flush=True)
 save('gap',rows)
