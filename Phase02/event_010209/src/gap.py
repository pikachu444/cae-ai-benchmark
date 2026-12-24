from start import *
from peaks import save,get
def gaps(d):
 k=d.name;folder=d.parent.name;data=get(here/'dyn'/k/'qc.json');meta=dict(peak_node=data['node'],peak_inst_t=data['sampled_ms'])
 task=cmd+'\n'+(here/'src/h3reader.py').read_text()+f"\nk={k!r};folder={folder!r};peak={meta['peak_node']};ts={meta['peak_inst_t']}\n"+r"""
m=json.loads((root/k/(k+'.json')).read_bytes())
ar=(root/k/(k+'.k')).read_text().split('*NODE\n')[1].split('*')[0].splitlines()
xyz=np.array([list(map(float,l.split()[1:4]))for l in ar if l.strip()])
n=m["impactor_node"]-1;N=m['nodes']
assert len(xyz)==N
mins=xyz[n:].min(0);maxs=xyz[n:].max(0)
start(k,'event_010209/'+folder);callback()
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
 import csv,time
 labels=list(csv.DictReader(open('dyn/manifest.csv')))
 done=set();info=[]
 while len(done)<28:
  for r in labels:
   k=r['label'];f=here/'dyn'/k/'qc.json'
   if k in done or not f.is_file():continue
   rows=[]
   for name in get(f)['parts'].split('/'):
    d=here/name/k
    assert name.startswith('part') or (d/'gap.json').is_file()
    x=get(d/'gap.json')if(d/'gap.json').is_file()else gaps(d)
    rows.append(x)
   a=get(f);q=min(rows,key=lambda p:abs(p['t_peak_inst']-a['sampled_ms']))
   rec=dict(k=k,min_gap_mm=min(p['min_gap_inside_mm']for p in rows),peak_inside=q['peak_in'],node=q['peak_node'],peak_gap=q['peak_gap'],max_out=max(p['max_out']for p in rows),tool_warp=max(p['platen_warp_mm']for p in rows),tool_slip=max(p['platen_slip_mm']for p in rows))
   print(k,*(round(rec[j],6)for j in ['min_gap_mm','peak_inside','peak_gap','tool_warp','tool_slip']),flush=True)
   info.append(rec);done.add(k);save('gap',info)
  if len(done)<28:time.sleep(13)
