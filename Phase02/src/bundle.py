from parts import load
import numpy as np,base64,zlib,json,pathlib as pl,csv,sys,collections,hashlib
def item_group(t,i,name):
 s=name.split('/')[-1].lower()
 if t=='ro':return {1:'뚜껑 나사',2:'주조 본체',3:'뚜껑 나사',4:'뚜껑',5:'뚜껑 나사',6:'부속 82003',7:'뚜껑 나사'}[i]
 if t=='fw':
  return ('확장 카드·프레임' if i<=7 else '키보드' if i<=85 else '팜레스트' if i==86 else '터치패드·버튼' if i<=88 else '하부 케이스' if i<=92 else '상부 덮개' if i in [93,105] else '힌지' if i in [98,99,100] else '화면·베젤')
 if t=='pack':
  return '원통형 셀' if s=='cells' else '셀 홀더' if 'cell holder' in s else '구리 연결판' if 'Copper plate' in name else '제어부·스위치' if i==270 or 'Switch' in name else '외함' if i==271 else '양단 커버' if i in [272,273] else '체결 부품'
 if t=='free':
  for patterns,n in [('molicel','P45B 셀'),('busbar|wire bond','버스바·본드'),('top cover','상부 커버'),('cold plate','냉각판·유로'),('thermal pad','열전달 패드'),('bottom holder|top holder','셀 홀더'),('pcb|surlok','기판·단자')]:
   if any(p in s for p in patterns.split('|')):return n
  return '체결·지지 부품'
 if t=='batt':return '프레임' if i==1 else '셀' if 3<=i<=6 else '회로·배선' if i<=11 or i==15 else '나사·기타'
 if t=='disp':return '패널' if i in [17,30,31] else '측면 브래킷' if 'brk' in s else '접착층' if 'adhesive' in s else '케이블·커넥터'
 if t=='hinge':return '화면측 브래킷' if i<=3 else '회전축' if i==4 else '베이스' if i==5 else '리벳'
def obj(t):
 if t.isnumeric():return load(t)
 out=[]
 for i,(name,v,f) in enumerate(load(t),1):
  if t in ['ro','fw','batt','disp','hinge','pack','free']:
   v=v[:,[0,2,1]];v[:,1]*=-1
  out.append((item_group(t,i,name),name,v,f,np.zeros((0,2),'i'),dict(id=i,kind='cad',n=None)))
 return out,{}
def write(t):
 os,meta=obj(t)
 data=[];groups=[];blob=bytearray();seen={}
 for g,n,v,f,e,row in os:
  if g not in groups:groups.append(g)
  mn=v.min(0);mx=v.max(0)
  assert np.isfinite(v).all() and len(f)>0 and f.min()>=0 and f.max()<len(v)
  assert not len(e) or (e.min()>=0 and e.max()<len(v))
  verts=np.rint((v.astype('d')-mn)/np.maximum(mx.astype('d')-mn,1e-12)*65535).clip(0,65535).astype('<u2')
  size=2 if len(v)<65536 else 4
  binpart=verts.tobytes()+b'\0'*(-verts.nbytes%4)+f.astype('<u%d'%size).tobytes()+e.astype('<u%d'%size).tobytes()
  k=hashlib.sha256(binpart).digest()
  if k not in seen:
   seen[k]=len(blob);blob.extend(binpart);blob.extend(b'\0'*(-len(blob)%4))
  data.append(dict(**row,g=groups.index(g),name=n,lo=mn.tolist(),hi=mx.tolist(),offset=seen[k],nv=len(v),nf=len(f),ne=len(e)))
 meta.update(groups=groups,parts=data,triangles=sum(x['nf'] for x in data),low=np.min([x['lo'] for x in data],axis=0).tolist(),high=np.max([x['hi'] for x in data],axis=0).tolist())
 pl.Path('build/'+t+'.json').write_text(json.dumps(meta,ensure_ascii=False,separators=(',',':')))
 raw=zlib.compress(blob,5)
 pl.Path('build/'+t+'.b64').write_bytes(base64.b64encode(raw))
 print(t,len(os),meta['triangles'],len(raw),np.round(np.subtract(meta['high'],meta['low']),2),collections.Counter(x[0] for x in os))
if __name__=='__main__':
 for t in sys.argv[1:]:write(t)
