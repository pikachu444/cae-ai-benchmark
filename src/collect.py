from pc_link import *
import traceback,numpy as np,zarr,math
b=V/'run/dyn01';dest=V/'out/dyn01';plan=rd(b/'plan.json')
def fetch_pc(folder,job='dyn01'):
 root=dest/'pc'/folder;root.mkdir(exist_ok=True,parents=True)
 name=job+'/res/'+folder+'/'
 f=root/'done.json'
 if not f.exists():dump(f,json.loads(pc("print((v/"+repr(name+'done.json')+").read_text())")))
 for key,h in rd(f)['files'].items():
  t=root/key;assert t.resolve().is_relative_to(root)
  if t.exists():assert sha(t)==h;continue
  t.parent.mkdir(exist_ok=True,parents=True);q=t.with_suffix('.tmp')
  with q.open('wb')as stream:
   subprocess.run(cmd,input=(base+'\nwith (v/'+repr(name+key)+").open('rb')as f:shutil.copyfileobj(f,sys.stdout.buffer)\n").encode(),stdout=stream,check=True,timeout=1200)
  assert sha(q)==h;os.replace(q,t)
 return root
def verify(root,archive=None):
 if (root/'verified.json').exists():return rd(root/'verified.json')
 e=root.name.split('_')[0]
 for key,h in rd(root/'done.json')['files'].items():
  assert (root/key).resolve().is_relative_to(root) and sha(root/key)==h
 t={x['run_id']:x for x in rows(V/'conf/index.csv')if x['run_id'].startswith(e)and x['split']=='test'}
 rr=[]
 for seed in plan['seeds']:
  folder=root/('seed%d'%seed);m=rd(folder/'fit.json');res=rd(folder/'test.json')
  assert m['config']['plan']==plan and m['config']['seed']==seed and m['steps']>=plan['min_steps']
  assert m['model_sha']==sha(folder/'best.pt') and set(q['id']for q in res['cases'])==set(t)and len(t)==len(res['cases'])
  for q in res['cases']:
   k=q['id'];base_path=archive if archive is not None else COMP/'work/dynamic'
   location=base_path/t[k]['example']/(k+'.zarr')
   if archive is None and not location.exists():location=V/'out/recovery/data'/t[k]['example']/(k+'.zarr')
   assert (location/'.verified').exists()
   g=zarr.open_group(str(location),mode='r')
   with np.load(folder/(k+'.npz')) as a:
    np.testing.assert_array_equal(a['times_ms'],g['time'][1:])
    pred,body=a['pred_mm'],a['body']
    rigid={p['id']for p in g.attrs['parts']if p['rigid']}
    assert rigid==({2,3,4} if e=='E03'else {2})
    # Independently construct the tool mask from shell connectivity.
    from crashbench.data.dataset import _mesh,_params
    mask=~np.isin(_mesh(g,_params(g,t[k]['example'])[1],t[k]['example']).node_part.numpy(),list(rigid))
    assert np.array_equal(body,mask)
    y=g['fields/displacement'][1:];assert pred.shape==y.shape
    err=(pred-y)[:,mask].astype(float)
    assert abs(np.sqrt(np.mean(err**2))-q['rmse_mm'])<1.e-5
    assert np.isfinite(pred).all()
    rr.append(dict(seed=seed,case=k,rmse_mm=q['rmse_mm'],sse=q['sse'],n=q['n'],steps=m['steps'],stop=m['stop'],gpu_s=m['seconds'],gpu_MiB=m['peak_MiB'],test_inference_s=res['inference_s'],peak_error_mm=q['pred']['peak_mm']-q['fe']['peak_mm'],peak_time_error_ms=q['pred']['time_ms']-q['fe']['time_ms'],probe_z_error_mm=q['pred']['probe_z_mm']-q['fe']['probe_z_mm']))
 table(root/'replay.csv',rr)
 r=summary(np.array([a['rmse_mm']for a in rr]).reshape(3,-1),rr)
 dump(root/'verified.json',r);return r
def summary(A,rr):
 rng=np.random.default_rng(7842);s,n=A.shape
 z=A[rng.integers(s,size=(5000,s,1)),rng.integers(n,size=(5000,1,n))].mean((1,2))
 return dict(seeds=s,n=n,case_mm=A.mean(),pooled_mm=math.sqrt(sum(z['sse']for z in rr)/sum(z['n']for z in rr)),ci95=np.quantile(z,[.025,.975]).tolist(),time=now())
def pcpoll():
 info=json.loads(pc(r"""
p=v/'dyn01';logs=sorted((p/'res').rglob('train.jsonl'),key=lambda x:x.stat().st_mtime)
l=logs[-1]if logs else None
x=dict(done=[q.parent.name for q in(p/'res').glob('*/done.json')],exit=get(p/'exit.json')if(p/'exit.json').exists()else None)
if l:
 x.update(model=l.parent.parent.name,run=l.parent.name,tail=json.loads(l.read_text().splitlines()[-1]),time=l.stat().st_mtime)
print(json.dumps(x))
"""));dump(dest/'pc.json',info)
 vals=[]
 for name in info['done']:
  r=verify(fetch_pc(name));vals.append(f"{name} 3시드 예측 회수·재검산 완료 {r['case_mm']:.4f} mm")
 if len(vals)<2:
  if info['exit']:vals.append('PC 종료 코드 '+str(info['exit']['code'])+' 확인 필요')
  elif 'tail'in info:
   l=info['tail'];label=info['run'].replace('lr','학습률 탐색 ').replace('seed','본학습 시드 ')
   vals.append(f"{info['model']} {label} {l['step']} step. 최근 학습 기록 {l['at'][:19]} UTC")
  else:vals.append('PC 데이터 준비 중')
 return vals
def kpoll():
 target=rd(b/'accepted.json')['slug']
 s=subprocess.check_output(['kaggle','kernels','status',target],text=True,timeout=70).strip().split('KernelWorkerStatus.')[-1].strip('"')
 dump(dest/'kaggle.json',dict(status=s,at=now(),target=target))
 if s!='COMPLETE':return ['비공개 E08 S·M 커널 1회 제출, 상태 '+s.splitlines()[0][:24]+'. 학습 단계는 회수 후 확인.']
 root=dest/'kaggle'
 if not list(root.rglob('exit.json')):
  subprocess.run(['kaggle','kernels','output',target,'-p',str(root)],check=True,timeout=1600)
 assert rd(next(root.rglob('exit.json')))==[0,0]
 vals=[]
 for f in sorted(root.rglob('done.json')):
  r=verify(f.parent);vals.append(f"{f.parent.name} 3시드 예측 회수·재검산 완료 {r['case_mm']:.4f} mm")
 assert len(vals)==2
 return vals
if __name__=='__main__':
 if not (dest/'run.json').exists():record(dest,dict(plan=sha(b/'plan.json'),bootstrap=5000,seed=7842))
 while True:
  msg=['### 신경망 재학습']
  for k,fun in [('PC',pcpoll),('Kaggle',kpoll)]:
   try:ls=fun()
   except Exception as ex:traceback.print_exc();ls=['확인 보류 '+type(ex).__name__+' (자동 재제출 없음)']
   msg+=['- '+k+' '+line for line in ls]
  print(now(),*msg,flush=True)
  (V/'out/status02.md').write_text('\n'.join(msg))
  if sum('재검산 완료' in r for r in msg)==4:break
  time.sleep(120)

