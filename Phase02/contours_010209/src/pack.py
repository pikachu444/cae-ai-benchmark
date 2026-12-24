"""Assemble existing FE and inference arrays for the offline viewer. No solver calls."""
from pathlib import Path as P
import numpy as np
from io import StringIO
import json,pickle,base64,zlib,hashlib,csv
out=P(__file__).resolve().parents[1];root=out.parent;source=root/'pilot_010209';stats={}
def load(p):return json.loads(p.read_bytes())
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,d):p.write_text(json.dumps(d,ensure_ascii=False,separators=(',',':')))
raw=bytearray()
def pack(a,t='<f4'):
 x=np.ascontiguousarray(a,dtype=t);assert np.isfinite(x).all()
 if t=='<u2':assert np.min(a)>=0 and np.max(a)<65536
 start=len(raw);raw.extend(x.tobytes());raw.extend(bytes((-len(raw))%4))
 return [start,x.size]
def finish(name,m):
 m['bin']=base64.b64encode(zlib.compress(raw,5)).decode()
 put(out/'work'/(name+'.json'),m)
 print(name,'%.2f MB'%(len(m['bin'])/1e6),flush=True);raw.clear()
def tri(f):
 a=f[:,[0,2,3]]
 return np.vstack([f[:,:3],a[a[:,1]!=a[:,2]]])
def skim(v,f):
 a,i=np.unique(f,return_inverse=True);return v[a],i.reshape(-1,3)
def context(k):
 sc=load(root/('structures_v1'if k!='09'else'systems_v2')/'work'/(k+'.scene'))
 buf=zlib.decompress(base64.b64decode(sc['bin']));items=[]
 def add(name,color,v,f,group,flags,stage='C'):
  items.append(dict(name=name,col=color,xyz=pack(v),ix=pack(f,'<u2'),group=group,flags=flags,stage=stage))
 for st,name,col,shift,hidden,base,dims,n,m,off,tag in sc['list']:
  g='both';flag=''
  if k=='09':
   if st=='C' and name not in ['터치 패널','수지 프레임','배터리 커버','카메라 렌즈','전면 금속 프레임','배터리','내부 커버','메인 보드'] and tag!='display':continue
   if tag=='CAD':g='review'
   if name=='배터리 커버':flag='back'
  elif tag=='FE':
   pid=int(name.split()[-1]);num=pid-2000000
   if k=='01' and num in [166,168]:
    q=car[pid]
    q=q[vv[q][:,:,0].mean(1)<=-681]
    x,y=skim(vv,tri(q));flag='skin' if num==168 else ''
    add(name,col,x,y,'result',flag)
    g='review'
   if k=='02' and (num==132 or st=='A'):g='review'
   if k=='02' and hidden:flag='skin'
   if k=='01' and num in [119,157,165,416,417,177,178]:flag='loose'
  else:g='review'
  v=np.frombuffer(buf,dtype='<u2',count=n*3,offset=off).reshape(-1,3).astype(float)/65535*np.array(dims)+np.array(base)
  f=np.frombuffer(buf,dtype='<u2'if n<65536 else'<u4',count=m*3,offset=off+((n*6+3)//4)*4).reshape(-1,3)
  assert n<65536 and f.max()<n
  add(name,col,v,f,g,flag,st)
 finish('ref'+k,dict(parts=items))
def measure(x,p):
 return np.linalg.norm(p-x)/np.linalg.norm(x)
def dyn(k,a):
 lab='D'+k+a;case=lab+'6';d=source/'dyn'/case
 b=(d/(case+'.k')).read_text()
 arr=lambda t:np.loadtxt(StringIO(b.split('*'+t+'\n',1)[1].split('*',1)[0]))
 nodes=arr('NODE');shell=arr('ELEMENT_SHELL').astype(int)
 assert np.array_equal(nodes[:,0],np.arange(1,len(nodes)+1))
 z=np.load(d/'samples.npz');n=z['u'].shape[1]
 assert np.max(abs(nodes[:n,1:4]-z['xyz']))<.003
 xyz=nodes[:n,[3,1,2]];data=source/'results';s=np.load(data/'direct'/(lab+'.npz'))
 c=len(s['xyz']);assert np.array_equal(z['xyz'][:c],s['xyz'])
 assert np.array_equal(z['u'][:,:c],s['truth'])
 parts=[];fields={}
 for pid in ([1,3,4]if k=='02' or a=='B' else[1,3]):
  ix=shell[shell[:,1]==pid,2:6]-1
  f=tri(ix)
  assert f.max()<n and f.min()>=0
  names=({1:'레일 내판',3:'레일 외판',4:'격판 · 절곡 웹'} if k=='01' else {1:'범퍼 빔',3:'좌측 크래시박스',4:'우측 크래시박스'})
  if pid==1 or k=='01' and pid==3:
   src=car[2000000+({1:166,3:168}[pid]if k=='01' else 132)]
   src=src[vv[src][:,:,0].mean(1)>-681]
   assert np.allclose(vv[src],xyz[ix],rtol=0,atol=.0002) and f.max()<c
  else:assert f.min()>=c
  parts.append(dict(name=names[pid],ix=pack(f,'<u2'),mode='common' if f.max()<c else 'extra',flag='skin' if k=='01' and pid==3 else ''))
 def field(p):return pack(p[:,:,[2,0,1]])
 fields['fea']=field(z['u'])
 for key,method in [('krr','pred'),('pod','rollout')]:
  fields[key]=field(s[method])
 for key,model in [('ct','CrashtralLite_S'),('ts','Transolver_2x32')]:
  q=np.load(data/model/(case+'.npz'))
  assert np.array_equal(q['truth'],z['u'])
  fields[key]=field(q['pred'])
 stats[case]=dict(n=n,c=c,feMax=float(np.linalg.norm(z['u'][-1,:c],axis=-1).max()),rel=measure(s['truth'],s['pred']),input=h(d/(case+'.k')),arrays=h(d/'samples.npz'))
 finish(case,dict(xyz=pack(xyz),parts=parts,fields=fields,n=n,c=c,t=z['time'].tolist(),kind=k))
def boundary(a):
 # CCX tet10 mid-edge order AB BC AC AD BD CD. Outward oriented triangles.
 def face(i,j,k):
  e={(0,1):4,(1,2):5,(0,2):6,(0,3):7,(1,3):8,(2,3):9}
  edge=lambda u,v:e[tuple(sorted((u,v)))]
  return [i,j,k,edge(i,j),edge(j,k),edge(k,i)]
 z=np.vstack([a[:,face(*f)]for f in [(0,2,1),(0,1,3),(1,2,3),(2,0,3)]])
 _,first,qty=np.unique(np.sort(z[:,:3],axis=1),axis=0,return_index=True,return_counts=True)
 assert qty.max()==2
 s=z[first[qty==1]]
 return s[:,[0,3,5,3,1,4,5,4,2,3,4,5]].reshape(-1,3)
def phone(tag,j,y):
 d=source/'phone'/tag;xyz=np.load(d/'mesh.npz')['xyz'];u=np.load(d/'field.npz')['u']
 assert len(u)==len(xyz)
 text=(d/'fe.inp').read_text();parts=[]
 for part,name in zip(['PANEL','PAD','FRAME','BUSH'],['뒤판 · 평판 모델','접합 패드','거치대 프레임','부싱']):
  cells=np.loadtxt(StringIO(text.split('*ELEMENT,TYPE=C3D10,ELSET='+part+'\n')[1].split('*')[0]),delimiter=',',dtype=int)[:,1:]-1
  f=boundary(cells)
  assert f.max()<len(xyz) and f.min()>=0
  parts.append(dict(name=name,ix=pack(f+629,'<u2'),mode='plate' if part=='PANEL'else 'mount',flag=''))
 xg,yg=np.meshgrid(np.linspace(-31,31,17),np.linspace(-82,62,37))
 grid=np.stack([xg,yg,xg*0-3.75],-1).reshape(-1,3)
 i=np.arange(629).reshape(37,17)[:-1,:-1].ravel()
 f=tri(i[:,None]+np.array([0,1,18,17]))
 parts.append(dict(name='뒤판 내면 · 공통 격자',ix=pack(f,'<u2'),mode='common',flag=''))
 field=y['truth'][j].reshape(-1,3)
 assert np.array_equal(field,np.load(d/'sensor.npy').reshape(-1,3))
 fields={'fea':pack(np.vstack([field,u])),'krr':pack(y['all_KRR'][j]),'mlp':pack(y['all_MLP'][j])}
 stats[tag]=dict(n=len(u),c=629,feMax=abs(field[:,2]).max()*1e3,rel=measure(field,y['all_KRR'][j].reshape(-1,3)),input=h(d/'fe.inp'),arrays=h(d/'field.npz'))
 finish(tag,dict(xyz=pack(np.vstack([grid,xyz])),parts=parts,fields=fields,n=len(u)+629,c=629,t=[0],kind='09'))
vv,_,car,_=pickle.load((root/'build/yaris.pkl').open('rb'))
for k in ['01','02','09']:
 context(k)
 if k!='09':
  for a in 'AB':dyn(k,a)
y=np.load(source/'results/09/test.npz')
for j,tag in enumerate(y['labels']):phone(str(tag),j,y)
put(out/'work'/'checks.json',stats)
