from peaks import *
def lobes(a,m):
 t=a[:,0];F=m*a[:,3];windows=[(0.,6.05)]
 if t[-1]>7:windows.append((6.05,t[-1]))
 out={}
 for i,(x,y) in enumerate(windows):
  j=np.argmax(np.where((t>=x)&(t<=y),F,-np.inf))
  before=np.where((F<.5*F[j])&(t<t[j]))[0][-1]
  after=np.where((F<.5*F[j])&(t>t[j]))[0][0]
  out['F'+str(i)]=F[j];out['t'+str(i)]=t[j];out['width'+str(i)]=t[after]-t[before]
 return out
def check():
 rows=[]
 for d in sorted(P('halfdt').glob('D*')):
  if not (d/'hist.npy').exists():continue
  k=d.name;m=get(d/'summary.json')['mass']
  ref=np.load(P('long')/k/'hist.npy')
  b=np.load(d/'hist.npy')
  a=ref[ref[:,0]<(6.051 if k[2]=='1'else 18.001)]
  p=calc(k,['halfdt'],'halfdt')
  j=a[:,3].argmax();i=b[:,3].argmax()
  g=lobes(a,m);h=lobes(b,m)
  r=dict(k=k,ratio=b[0,11]/a[0,11],window_ms=b[-1,0],F=m*a[j,3],ms=a[j,0],Ffine=m*b[i,3],msFine=b[i,0],diff_pct=100*(b[i,3]/a[j,3]-1),dms=b[i,0]-a[j,0],contact_diff_pct=p['contact_diff_pct'],mom_diff_pct=p['mom_diff_pct'],added=p['added_kg'],energy=p['energy_drift_pct'],travel_fine=p['travel_mm'],**g,**{'fine_'+key:x for key,x in h.items()})
  print(k,*[round(float(x),6)for x in list(r.values())[1:]],flush=True)
  rows.append(r)
 if rows:save('stepcheck',rows)
if __name__=='__main__':check()
