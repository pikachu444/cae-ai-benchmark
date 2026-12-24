def field(k,folders,hashes):
 meta=json.loads((root/k/(k+'.json')).read_bytes())
 n=meta['impactor_node']-1
 path=out/'training'/'dyn'/k;path.mkdir(parents=True,exist_ok=True)
 import io
 for suffix in ['.json','.k']:
  p=root/k/(k+suffix)
  if not (path/p.name).exists():shutil.copyfile(p,path/p.name)
  assert sha(p)==sha(path/p.name)
 fp=path/'samples.npz'
 if fp.exists():
  with np.load(fp) as r:assert list(r['hashes'])==hashes
  return fp
 t=[];meta_list=[];disp=[];tim=[];last=None
 for fold,h in zip(folders,hashes):
  who='event_010209' if fold.startswith('part') else 'reliability_010209'
  d=root.parent/who/fold/k
  assert sha(next(d.glob('*.h3d')))==h
  s=(d/'engine.log').read_text('latin1')
  assert 'NORMAL TERMINATION' in s and 'ERROR TERMINATION' not in s
  err=max(abs(float(i))for i in re.findall(r'ERR=\s*([\d+.-]+)%',s))
  st=list(d.glob('*_0000.out'))
  warning=sorted(set(re.findall(r'WARNING ID\s*:\s*(\d+)',st[0].read_text('latin1')))) if st else []
  start(k,who+'/'+fold);callback()
  assert kinds[2]=='Displacement'and kinds[4]=='Max_Displacement'and kinds[5]=='Maximum Contact Forces Over time'
  for ii,(sim,instant)in enumerate(zip(sims,times)):
   ds.clear();api('ReadDatasets',sim,sc[0]);frame={}
   for q in ds:
    if q[8] not in [2,4,5]:continue
    invoke('Hyper3DReadDatasetData',[P0,U,U,U,P0],[f,*q[-3:],None])
    x,y=arrays.pop();assert (x[:n]==np.arange(1,n+1)).all()
    assert np.isfinite(y[:n]).all()
    frame[q[8]]=y[:n]
   a,b,c=[np.linalg.norm(frame[j],axis=1)for j in [2,4,5]]
   t.append([instant,a.max(),a.argmax()+1,b.max(),b.argmax()+1,c.max(),c.argmax()+1,(a-b).max(),0 if last is None else (last-b).max()])
   last=b
   target=len(disp)*.5
   if instant>=target:
    if target==0:
     assert instant==0 and abs(frame[2]).max()<1.e-5
     disp.append(frame[2])
    else:
     assert tp<=target<=instant and instant-tp<.102,(tp,instant,target)
     disp.append(prev+(frame[2]-prev)*((target-tp)/(instant-tp)))
    tim.append(target)
   prev=frame[2];tp=instant
  api('ImportClose')
  meta_list.append(dict(folder=fold,n=len(times),first=times[0],last=times[-1],err=err,warning=warning))
 assert np.min(np.diff(np.asarray(t)[:,0]))>0
 coords=np.loadtxt(io.StringIO((path/(k+'.k')).read_text().split('*NODE\n')[1].split('*')[0]))
 assert (coords[:n,0]==np.arange(1,n+1)).all()
 temp=path/'session.npz'
 np.savez_compressed(temp,u=np.stack(disp),time=np.array(tim),xyz=coords[:n,1:4],native=np.array(t),hashes=hashes,audit=json.dumps(meta_list))
 assert not fp.exists();temp.rename(fp)
 return fp
fout=field(k,folders,hashes)
print(sha(fout),base64.b64encode(fout.read_bytes()).decode())

