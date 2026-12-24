from start import *
from peaks import save
def audit(batch):
 script=cmd+'\n'+(here/'src/h3reader.py').read_text()+f"\nbatch={batch!r}\n"+r"""
a=[]
for k,folder,ts,node in batch:
 d=out/folder/k
 orig=d if folder in ['nominal','long','halfdt']else out/'long'/k
 st=(orig/(k+'_0000.out')).read_text('latin1')
 m=float(st.split('TOTAL MASS AND MASS CENTER')[1].splitlines()[4].split()[0])
 mass=json.loads((root/k/(k+'.json')).read_bytes())['params']['mass']
 w_ids=sorted(set(re.findall(r'WARNING ID\s*:\s*(\d+)',st)))
 lg=(d/'engine.log').read_text('latin1')
 err=max(abs(float(i))for i in re.findall(r'ERR=\s*([\d+.-]+)%',lg))
 stat=json.loads((d/'extracted.json').read_bytes())
 assert stat['h3d']==sha(next(d.glob('*.h3d'))) and 'NORMAL TERMINATION' in lg
 assert sha((root/k/(k+'.k')))==stat['original']
 start(k,folder);callback()
 idx=np.abs(np.array(times)-ts).argmin()
 api('ReadDatasets',sims[idx],sc[0])
 item=dict(k=k,folder=folder,node=node,t=times[idx],mass_kg=m,shell_kg=m-mass,war_ids=w_ids,rigid_warning='*MAT_RIGID ID: 2' in st,err_pct=err,err_count=lg.count('ERROR ID'),warning_count=lg.count('WARNING ID'),native=stat['h3d'],steps=stat['cycles'],frames=len(sims))
 for q in ds:
  if q[8] not in (2,4):continue
  invoke('Hyper3DReadDatasetData',[P0,U,U,U,P0],[f,*q[-3:],None])
  x,y=arrays.pop();pt=y[x==node][0]
  item[kinds[q[8]]]=pt.tolist()
 a.append(item)
 api('ImportClose')
print(json.dumps(a))
"""
 return json.loads(pc(script,wait=220).splitlines()[-1])
if __name__=='__main__':
 batch=[];items=[]
 for folder in ['long','tail','release','nominal','halfdt']:
  for d in sorted((here/folder).glob('D*')):
   if not (d/'h3.json').exists():continue
   if (d/'audit.json').exists():
    items.append(json.loads((d/'audit.json').read_bytes()));continue
   v=json.loads((d/'h3.json').read_bytes());batch.append([d.name,folder,v['peak_time_upper'],v['peak_node']])
 if batch:
  for a in audit(batch):
   (here/a['folder']/a['k']/'audit.json').write_text(json.dumps(a,indent=1))
   print(a['k'],a['folder'],round(a['shell_kg'],5),a['err_pct'],a['war_ids'],a['warning_count'],np.round(a['Max_Displacement'],3))
   items.append(a)
 save('audit',items)

