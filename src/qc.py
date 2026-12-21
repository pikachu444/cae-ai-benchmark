from pc_link import *
from collections import Counter
import math
orig=C/'data_v1/raw/index.csv'
dest=V/'out/qc'
cfg={'energy_error_full':.05,'hg_ratio':.10,'part_he_ratio':.10,'dt_drop':10}
if __name__=='__main__':
 t=rows(orig)+[rd(f)['row']for f in sorted((V/'out/recovery').glob('E*.json'))]
 assert len(set(r['run_id']for r in t))==len(t)==1318
 if not (dest/'run.json').exists(): record(dest,dict(n=len(t),index=sha(orig),limits_lt=cfg,high_angle_deg=18,e02_new_test_n=4,order='sha256 cae-20261221'))
 for j in range(0,len(t),40):
  f=dest/f'block{j:04d}.json'
  if f.exists():continue
  q=json.loads(pc('pairs='+repr([(r['example'],r['run_id']) for r in t[j:j+40]])+"""
sys.path[:0]=[str(s),str(d)]
import qc
out={}
for ex,k in pairs:
 r=s/ex/'runs'/k
 result=qc.evaluate(r)
 out[k]=dict(result,history_sha=sha(r/'history.csv') if (r/'history.csv').exists() else None,source=sha(s/'qc.py'))
print(json.dumps(out))
""",360).splitlines()[-1])
  dump(f,q);print(now(),j+len(q),flush=True)
 m={k:q for p in dest.glob('block*.json')for k,q in rd(p).items()}
 assert len(set(q['source']for q in m.values()))==1
 good=[];bad=[];decision=[]
 for r in sorted(t,key=lambda r:r['run_id']):
  k=r['run_id'];q=m[k];reason=[key for key,v in cfg.items()if not(q.get(key)!=None and 0<=q[key]<v)]
  if not q['passed'] or q['termination']!='normal' or q['negative_volume']!=False: reason.append('solver_qc:'+str(q['reason']))
  a={x:r.get(x,'')for x in t[0]};a.update({x:q[x]for x in a if x in q})
  a.update(run_id=k,old_split=r['split'],qc='full_v2',reasons='|'.join(reason))
  if reason:bad.append(a)
  else:good.append(a)
 hi=[a for a in good if a['run_id'].startswith('E02') and json.loads(a['params'])['angle']>=18]
 for a in sorted((r for r in hi if r['split']=='train'),key=lambda a:hashlib.sha256(('cae-20261221'+a['run_id']).encode()).digest())[:4]:a['split']='test'
 assert min(Counter(a['split'] for a in hi)[k]for k in ('val','test'))>=2
 assert not any(r['old_split']!='train'and r['split']=='train'for r in good)
 table(dest/'index.csv',good);table(dest/'excluded.csv',bad)
 result=dict(accepted=len(good),excluded=len(bad),counts=Counter(r['split']for r in good),E02_high=Counter(a['split']for a in hi),qc_sha=next(iter(m.values()))['source'],sha=sha(dest/'index.csv'))
 dump(dest/'split.json',result);print(result)

