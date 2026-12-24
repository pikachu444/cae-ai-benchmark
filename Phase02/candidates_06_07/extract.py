import zipfile,numpy as np,struct,pickle,sys,json,hashlib,pathlib
from pathlib import Path as P
sys.path.insert(0,'../src')
from bundle import write
from catalog import A
src=P('../raw/gear.zip')
sha=hashlib.sha256(src.read_bytes()).hexdigest()
assert sha.startswith("8e90cea97a84")
b=zipfile.ZipFile(src).read('Differential_Housing.gda')
assert len(b)==18798031
assert struct.unpack_from('<i',b,714183)==(55525,)
assert struct.unpack_from('<i',b,2490995)==(150015,)
import collections
a=np.frombuffer(b,dtype='i4,3f8,i4',offset=714187,count=55525)
v=a['f1'].copy();pos=2490999;g=collections.defaultdict(list)
for n in range(150015):
 i,nn,t,fl=struct.unpack_from('<iiii',b,pos)
 if not 1<=nn<=10:print('stop',pos,n,i,nn,t,fl);break
 g[nn,t,fl].append(struct.unpack_from('<'+'i'*nn,b,pos+16))
 pos+=16+nn*4
f=np.array(g[3,3,0])

assert pos==6508399 and len(f)==111114 and np.isfinite(v).all() and len(np.unique(a['f0']))==len(v)
assert f.min()==0 and f.max()==len(v)-1 and len(np.unique(f))==len(v)
l=np.arange(len(v))
for _ in range(80):
 m=l.copy()
 np.minimum.at(l,f.ravel(),np.repeat(l[f].min(1),3))
 l=l[l]
 if np.array_equal(m,l):break
assert len(np.unique(l))==2
out=[]
for r,n,ko in [(0,'Carrier','캐리어 본체'),(8150,'Cover','커버')]:
 idx=np.where(l[f[:,0]]==r)[0]
 u,inv=np.unique(f[idx],return_inverse=True)
 assert (l[u]==r).all()
 y=v[u];q=inv.reshape(-1,3)
 edge=np.stack([q,np.roll(q,-1,axis=1)],axis=-1).reshape(-1,2)
 E,c=np.unique(np.sort(edge,axis=1),return_counts=True,axis=0)
 assert np.all(c==2)
 print(n,len(y),len(q),len(E),y.min(0),y.max(0))
 print('repeated oriented edges',len(edge)-len(np.unique(edge,axis=0)))
 assert np.all(np.linalg.norm(np.cross(y[q[:,0]]-y[q[:,1]],y[q[:,0]]-y[q[:,2]]),axis=1)>1e-9)
 out.append((ko,n,y.astype('f'),q.astype('i'),E.astype('i'),dict(id=len(out)+1,n=len(q),kind='surface')))
with open('build/06.pkl','wb') as w:pickle.dump((out,dict(nodes=len(v),elements=len(f),materials=0)),w)
write('06')
cat={'06':dict(k='06',num='06B',title='차동기어 하우징',desc='캐리어 · 커버',source='Altair SimLab · OS-SL-T 1030',url=A,href='https://help.altair.com/simulation/tutorials/hwsolvers/optistruct/OS-SL-T-1030/Differential_Housing.zip',sha=sha,aim='캐리어의 보강 리브와 플랜지, 커버의 체결공을 확인하세요. 커버를 끄거나 분해하면 안쪽 면과 맞닿는 윤곽을 볼 수 있습니다.',limit='교육 예제의 원 재료는 주철입니다. GDA에서 읽은 표면만 표시합니다. 튜토리얼에서 추가하는 볼트 10개와 접촉·하중·체적 요소는 포함하지 않았습니다.',cam=[.96,-.83,.61],colors=[0,2],hidden=[],ex=.42,meta=json.loads(P('build/06.json').read_bytes()))}
js=P('../src/viewer.js').read_text()
js=js[:js.index('const navs=')]+"const navs=[['06','주철 차동기어 하우징 · 표면 검토']];\n"+js[js.index('const extra='):]
js=js.replace(":'05');",":'06');").replace("if(K==='01')return new V","if(K==='06')return new V(0,i===1?-.60:.08,0);if(K==='01')return new V")
js=js.replace("?'CDB':'KEY'","?'CDB':'GDA'").replace('선택한 파트의 절점과 요소만 집계했습니다.', '표면만 표시했습니다.').replace("['재료 ID',fmt(M.materials)]","['표면 모서리','166,671']").replace('원본 절점','표면 절점').replace('원본 요소','표면 삼각형').replace('원본 이름','부품 이름').replace('원본 중 선택한 셸·솔리드 기준입니다. 재료 ID 수는 재질 종류와 다릅니다. 연결용 빔과 접촉 카드는 표시에서 제외했습니다.','표면 두 덩어리를 연결성으로 분리했습니다. 이름은 Altair 제공 그림과 위치로 대조했습니다. 개별 번호는 표시 순번입니다.').replace("'FE 요소선'","'표면 요소선'")
js=js.replace("if(mode==='detail'){","if(mode==='detail'){if(K==='06'){pick=0;explode=0;aim([.35,-1,.36])}")
src=P('../src/review.html').read_text().replace("+'0'","+'0'").replace('형상 검토실','하우징 검토실')
for key,data in [('LICENSE',P('../raw/three.LICENSE').read_text()),('THREE',P('../raw/three.js').read_text()),('JS',js.replace("'<b>0'+(i+1)","'<b>06B'+''")),('CATALOG',json.dumps(cat,ensure_ascii=False)),('BLOBS',json.dumps({'06':P('build/06.b64').read_text()})),('PREVIEWS',json.dumps({'06':'data:image/jpeg;base64,'+__import__('base64').b64encode(P('build/06-main.jpg').read_bytes()).decode()}) if P('build/06-main.jpg').exists() else '{}')]:
 src=src.replace('@@'+key+'@@',data)
P('review/CAE-02.html').write_text(src)
