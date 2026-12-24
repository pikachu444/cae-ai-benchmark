from start import *
def extract(k,folder):
 d=here/folder/k
 assert d.is_dir() and (d/'summary.json').is_file()
 script=cmd+'\n'+(here/'src/h3reader.py').read_text()+f"\nk={k!r};folder={folder!r}\n"+r"""
start(k,folder);callback()
assert kinds[2]=='Displacement' and kinds[4]=='Max_Displacement' and kinds[5]=='Maximum Contact Forces Over time',kinds
meta=json.loads((root/k/(k+'.json')).read_bytes())
ncut=meta['impactor_node']-1
data=[]; last=None
for i,(idx,t) in enumerate(zip(sims,times)):
 ds.clear();api('ReadDatasets',idx,sc[0]);frame={}
 for q in ds:
  if q[8] not in [2,4,5]:continue
  invoke('Hyper3DReadDatasetData',[P0,U,U,U,P0],[f,*q[-3:],None])
  x,y=arrays.pop()
  assert np.isfinite(y).all()
  assert (x[:ncut]==np.arange(1,ncut+1)).all()
  frame[q[8]]=y[:ncut].astype(float)
 a,b,c=[np.linalg.norm(frame[j],axis=1)for j in [2,4,5]]
 data.append([t,a.max(),a.argmax()+1,b.max(),b.argmax()+1,c.max(),c.argmax()+1,np.max(a-b),np.max(last-b)if last is not None else 0,-frame[2][:,2].min()])
 last=b
 if abs(t-6)<.001:common=frame[2]
api('ImportClose')
print(json.dumps(dict(n=ncut,kind=kinds,series=data),default=int))
"""
 result=json.loads(pc(script,wait=180).splitlines()[-1])
 a=np.array(result.pop('series')); assert np.all(np.diff(a[:,0])>0) and np.isfinite(a).all()
 result['columns']=['time_ms','inst_mm','inst_node','tmax_mm','tmax_node','contactTMAX_kN','contact_node','D_minus_TMAX','TMAX_drop','max_neg_Z_mm']
 np.savetxt(d/'h3.csv',a,delimiter=',',header=','.join(result['columns']))
 j=int(a[:,3].argmax())
 i=np.argmax(a[:,1])
 result.update(peak_tmax=a[j,3],peak_node=int(a[j,4]),peak_inst=a[i,1],peak_inst_t=a[i,0],peak_time_lower=a[max(0,j-1),0],peak_time_upper=a[j,0],contact=a[:,5].max(),first=a[0,0],last=a[-1,0],max_deficit=a[:,7].max(),max_step_drop=a[:,8].max(),axial_sampled=a[:,9].max())
 (d/'h3.json').write_text(json.dumps(result,indent=1))
 print(k,folder,*[round(result[x],5)for x in ['peak_tmax','peak_node','peak_inst','peak_inst_t','peak_time_lower','peak_time_upper','first','last','max_deficit','max_step_drop','contact']],flush=True)
if __name__=='__main__':
 for label in sys.argv[1:]:
  folder,k=label.split('/');extract(k,folder)
