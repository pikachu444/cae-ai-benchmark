from peaks import *
from metrics import scores,rel,common_n
from collections import defaultdict
def rows(p):return list(csv.DictReader(open(p)))
def static():
 d=P('results/09');q=get(d/'metrics.json');rep=get(d/'replay.json')
 a=np.load(d/'test.npz');b=np.load('../pilot_010209/results/09/test.npz')
 assert np.array_equal(a['labels'],b['labels'])
 comp=[];recalc=[]
 for name,item in q.items():
  for j,k in enumerate(a['labels']):
   v=a['truth'][j];p=a[name][j];u=b[name][j];r=item['records'][j]
   assert k==r['case'] and abs(rel(v,p)-r['relL2'])<1.e-8
   comp.append(dict(model=name,case=str(k),before_old_pct=100*rel(b['truth'][j],u),before_on_new_pct=100*rel(v,u),new_pct=100*rel(v,p),peak_FE_um=1000*r['peak_mm'],pred_um=1000*r['pred_peak_mm'],peak_err_um=1000*r['peak_abs_mm'],center_err_um=1000*r['center_z_error_mm']))
  group=comp[-6:]
  e=dict(model=name,train_s=item['train_s'],infer_ms=item['infer_ms'],rank=item['rank'],validation_pct=100*item['validation'])
  for t in ['before_old_pct','before_on_new_pct','new_pct','peak_err_um','center_err_um']:
   e[t]=float(np.mean([abs(r[t])for r in group]))
  if not name.endswith('_Mean'):assert abs(rep[name]*100-e['new_pct'])<.00025
  print(name,*[round(e[k],4) for k in ['before_old_pct','before_on_new_pct','new_pct','peak_err_um','train_s','infer_ms']],item['rank'])
  recalc.append(e)
 save('static_tests',comp);save('static_models',recalc)
def checks():
 data=rows('report/static.csv')
 for k in ['train','validation','test']:
  a=[r for r in data if r['split']==k]
  if a:print(k,len(a),'change',np.round([min(float(r['rel_change_pct'])for r in a),max(float(r['rel_change_pct'])for r in a)],2),'q<.01',sum(float(r['qmin'])<.01 for r in a))
 T={(int(r['pitch']),float(r['width']),float(r['thickness']),r['k'][-1]):float(r['grid_peak_um'])for r in data}
 if len(T)==54:
  wins=[T[a,w,t,'A']-T[a,w,t,'B'] for a,w,t,side in T if side=='A']
  print('B lower',sum(d>0 for d in wins),'range',min(wins),max(wins))
  for idx in range(3):
   checks=[]
   for key,baseval in T.items():
    opts=sorted({k[idx]for k in T})
    if key[idx]!=opts[0]:continue
    series=np.array([T[key[:idx]+(v,)+key[idx+1:]]for v in opts])
    checks.append((series[-1]/series[0]-1)*100)
    if not (np.diff(series)<0.).all() and idx==2:print('inspect thickness',key,series)
   print('param',idx,'min/median/max pct',np.round(np.percentile(checks,[0,50,100]),2))
def dynamic():
 d=P('results/direct');info=get(d/'metrics.json');assert len(get(d/'replay.json'))==4
 tab=[];perf=[];pks=[]
 for tag,r in info.items():
  k=tag+'6';q=np.load(d/(tag+'.npz'));T=r['T'];n=common_n(k[1:3]);assert n==r['n']
  truth=q['truth'];t=np.arange(T)*.5;qc=get(P('dyn')/k/'qc.json');end=qc['lastcontact_ms'];assert t[-1]>=end
  def metric(name,p,step=False,tm=None):
   assert truth.shape==p.shape
   ix=slice(1,None) if step else slice(None)
   peak=np.max(np.linalg.norm(truth,axis=-1));est=np.max(np.linalg.norm(p,axis=-1))
   item=dict(k=k,method=name,n=n,T=T,end=t[-1],last_contact_ms=end,relL2_pct=100*rel(truth[ix],p[ix]),early_pct=100*rel(truth[int(step):13],p[int(step):13]),post6_pct=100*rel(truth[13:],p[13:]),last_pct=100*rel(truth[-1],p[-1]),rms_mm=scores(truth[ix],p[ix])['vector_rms_mm'],abs_max_mm=float(np.max(np.linalg.norm(truth[ix]-p[ix],axis=-1))),peak_field_mm=peak,pred_field_mm=est,t_field=t[np.linalg.norm(truth,axis=2).max(1).argmax()],t_pred=t[np.linalg.norm(p,axis=2).max(1).argmax()],inference_ms=tm)
   tab.append(item)
  metric('Direct kernel',q['pred'],tm=r['direct']['inference_ms'])
  metric('POD-AR rollout',q['rollout'],tm=r['ar']['inference_ms'])
  metric('POD-AR one step',q['one_step'],True,r['ar']['step_inference_ms'])
  ref=np.stack([np.load(P('dyn')/(tag+str(j))/'samples.npz')['u'][:T,:n]for j in range(5)]).mean(0)
  metric('Mean',ref)
  for model in ('Transolver_2x32','CrashtralLite_S'):
   root=P('results')/model
   if not (root/'recovered.json').exists():continue
   z=np.load(root/(k+'.npz'));assert np.array_equal(z['truth'][:T,:n],truth)
   metric(model,z['pred'][:T,:n])
  pks.append(dict(k=k,**{'fe_'+z:v for z,v in r['actual'].items()},**{'pred_'+z:v for z,v in r['predicted'].items()},**{'err_'+z:v for z,v in r['err'].items()},curve_max_kN=r['curve']['peak_kN'],curve_ms=r['curve']['ms'],curve_error_pct=100*r['curve']['relL2'],force_min_kN=r['curve']['min_kN']))
 save('dynamic_tests',tab);save('response_tests',pks)
 for name in dict.fromkeys(r['method']for r in tab):
  xs=[r for r in tab if r['method']==name]
  item=dict(method=name)
  for key in ['relL2_pct','early_pct','post6_pct','rms_mm','last_pct']:
   for prefix in ['01','02','both']:
    aa=[v[key]for v in xs if prefix=='both'or v['k'][1:3]==prefix]
    item[key+'_'+prefix]=float(np.mean(aa))
  if name in ['CrashtralLite_S','Transolver_2x32']:
   cc=get(P('results')/name/'metrics.json')
   item['train_s']=cc['train_s'];item['gpu_MiB']=cc['peak_gpu_MiB'];item['device']=cc['device'];item['selected']=cc['selected']
   item['frame_ms']=float(np.mean([x['per_frame_ms']for x in cc['test'].values()]))
  elif name!='Mean':
   item['train_s']=sum(m['direct' if name.startswith('Direct')else'ar']['train_s']for m in info.values())
   item['frame_ms']=float(np.mean([x['inference_ms']/(x['T']-int(name=='POD-AR one step'))for x in xs]));item['device']='CPU'
  print(name,*[round(item['relL2_pct_'+p],4)for p in ('01','02','both')])
  perf.append(item)
 save('dynamic_models',perf)
if __name__=='__main__':
 if P('report/static.csv').exists():checks()
 if P('results/direct/replay.json').exists():dynamic()
 if P('results/09/replay.json').exists():static()

