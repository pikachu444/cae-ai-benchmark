from start import *
def investigate(seq,k="D01B5"):
 script=cmd+'\n'+(here/'src/h3reader.py').read_text()+f"\nk={k!r};seq={seq!r}\n"+r"""
import io
meta=json.loads((root/k/(k+'.json')).read_bytes());n=meta['impactor_node']-1;N=meta['nodes']
raw=(root/k/(k+'.k')).read_text()
c=np.loadtxt(io.StringIO(raw.split('*NODE\n')[1].split('*')[0]))[:,1:4]
elem=np.loadtxt(io.StringIO(raw.split('*ELEMENT_SHELL\n')[1].split('*')[0])).astype(int)
part=np.zeros(N,int);part[elem[:,2:6]-1]=elem[:,1:2]
lower=c[n:].min(0);upper=c[n:].max(0)
rows=[]
for i in seq:
 start(k,'event_010209/part%d'%i);callback()
 for sim,t in zip(sims,times):
  ds.clear();api('ReadDatasets',sim,sc[0])
  q=next(q for q in ds if q[8]==2)
  invoke('Hyper3DReadDatasetData',[P0,U,U,U,P0],[f,*q[-3:],None])
  ids,u=arrays.pop();assert np.array_equal(ids[:N],np.arange(1,N+1))
  x=c[:n]+u[:n]
  edge=np.minimum(x[:,:2]-lower[:2],upper[:2]-x[:,:2]).min(1)
  gap=lower[2]+u[n:N,2].mean()-x[:,2]
  outside=edge<0;back=gap<0;inside=~outside
  j=np.argmin(np.where(inside,gap,np.inf))
  behind=inside&back
  near=(abs(gap)<1.6)&(edge>=-1.6)
  crossed=behind.sum()
  rows.append([t,gap[j],j+1,edge[j],int(crossed),int((outside&back).sum()),max(edge[behind])if crossed else -99,int((near&back).sum()),int((near&~back).sum()),part[j],*x[j],lower[2]+u[n:N,2].mean()])
 api('ImportClose')
print(json.dumps(rows,default=float))
"""
 rows=np.array(json.loads(pc(script,wait=290).splitlines()[-1]))
 hist=np.vstack([np.load(here/f'part{i}'/k/'hist.npy')for i in seq])
 force=np.interp(rows[:,0],hist[:,0],hist[:,3])*65
 allrows=np.column_stack((rows,force))
 np.savetxt(here/'report'/('edge_nodes_%s_%d-%d.csv'%(k,seq[0],seq[-1])),allrows,delimiter=',',header='time,min_gap_inside,node,edge_distance,Nbehind_inside,Nbehind_outside,max_edge_inside,back_near,front_near,part,x,y,z,plate_z,F')
 for a in allrows[::max(len(allrows)//12,1)]:print(np.round(a,2))
 for j in [0,4,5,7]:
  b=np.where((rows[:,j]<0)if j==0 else (rows[:,j]>0))[0]
  if len(b):print('first',j,allrows[b[0]].round(3))
 print('worst inside',allrows[allrows[:,1].argmin()].round(3))
if __name__=='__main__':investigate([int(n)for n in sys.argv[1:]])

