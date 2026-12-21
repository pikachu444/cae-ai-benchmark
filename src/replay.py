from context import *
from collections import Counter
import numpy as np,zarr,math
out=V/'out/replay';ar=V/'out/ar2ms'
old=rows(REP/'dynamic_verified.csv')
def mask(k,ex):
 g=zarr.open_group(str(COMP/'work/dynamic'/ex/(k+'.zarr')),mode='r')
 return g['mesh/node_part'][:],{q['id'] for q in g.attrs['parts']if q['rigid']}
def legacy():
 result=[];cache={}
 for a in old:
  e=a['example'];t=rd(source(a)/'test.json')
  count=Counter(f['run_id']for f in t['per_time'])
  if e not in cache:
   c=Counter();rig=None
   for k,n in count.items():
    ids,s=mask(k,t['per_time'][0]['example'])
    assert rig in (None,s);rig=s
    for i,j in zip(*np.unique(ids,return_counts=True)):c[int(i)]+=int(j)*n
   cache[e]=(c,rig,count)
  c,rig,q=cache[e];assert count==q
  sse={b['part_id']:b['displacement_rmse_mm']**2*c[b['part_id']] for b in t['per_part']}
  assert abs(math.sqrt(sum(sse.values())/sum(c.values()))-t['overall']['displacement_rmse_mm'])<1e-6
  body=[i for i in sse if i not in rig]
  result.append(dict(example=e,model=a['model'],cases=len(count),all_pooled_mm=t['overall']['displacement_rmse_mm'],body_pooled_mm=math.sqrt(sum(sse[i]for i in body)/sum(c[i]for i in body)),excluded=sorted(rig),sha=sha(source(a)/'test.json')))
 table(out/'legacy60.csv',result)
def compare():
 r=[];msg=['### AR 시간간격 대조','- 과거 0.5 ms로 전개한 결과와 2 ms로 전개한 결과를 동일한 2 ms 시점의 전체 노드로 짝지어 비교합니다. 아래 변형체 수치는 모든 강체를 제외합니다. E03은 상단 임시 집계에 고정 지지대가 포함되므로 이 표만 사용합니다.']
 for a in old:
  if a['model']!='meshgraphnet_ar':continue
  t=rd(source(a)/'test.json');e=a['example'];by={(f['run_id'],f['frame']):f for f in t['per_time']}
  for f in sorted(ar.glob(e+'_*.json')):
   k=f.stem;file=f.with_suffix('.npz')
   with np.load(file) as z:
    u=z['truth'];tt=z['times'];fr=z['frames'];j=np.where(abs(np.diff(tt)-2)<.01)[0]+1
    assert j.size and np.all(j==np.arange(1,len(j)+1))
    y=[by[k,int(fr[l])]for l in j]
    assert all(abs(x['time_ms']-tt[l])<1e-4 for x,l in zip(y,j))
    ids,rig=mask(k,y[0]['example']);m=~np.isin(ids,list(rig))
    prev=np.mean([x['displacement_rmse_mm']**2 for x in y])**.5
    roll=(z['rollout'][j]-u[j]).astype(float);one=(z['one_step'][j]-u[j]).astype(float)
    b=roll[:,m];o=one[:,m];metric=lambda x:float(np.sqrt(np.mean(x**2)))
    r.append(dict(example=e,case=k,old05_all_mm=prev,new2_all_mm=metric(roll),new2_body_mm=metric(b),new2_one_body_mm=metric(o),n=b.size,sse=float((b*b).sum()),excluded=sorted(rig)))
  block=[x for x in r if x['example']==e]
  if block:
   M=lambda k:np.mean([x[k]for x in block])
   pooled=math.sqrt(sum(x['sse']for x in block)/sum(x['n']for x in block))
   msg.append(f"- {e} {len(block)}/{t['runs']}건. 전체 케이스 평균 {M('old05_all_mm'):.3f} → {M('new2_all_mm'):.3f} mm. 변형체 한 스텝 {M('new2_one_body_mm'):.3f}, 연속 {M('new2_body_mm'):.3f}, 연속 노드·시점 가중 {pooled:.3f} mm.")
 table(out/'paired.csv',r);(V/'out/status05.md').write_text('\n'.join(msg));print(now(),len(r),flush=True)
if __name__=='__main__':
 if not (out/'run.json').exists():record(out,dict(source=sha(REP/'dynamic_verified.csv'),ar=sha(ar/'run.json'),step_ms=2))
 if not (out/'legacy60.csv').exists():legacy()
 last=-1
 while True:
  n=len(list(ar.glob('E??_*.json')))
  if n!=last:compare();last=n
  if n==118:break
  time.sleep(120)
