from peaks import *
from metrics import rel
from eligibility import validate_roles
def read(file):return list(csv.DictReader(open(file)))
def check_dyn():
 rows=read('dyn/manifest.csv')
 q=[get(P('dyn',r['label'],'qc.json'))for r in rows]
 grants=validate_roles(q)
 test={r['label']for r in rows if r['split']=='test'}
 assert len(test)==4 and len(set(v['sha']for v in q))==28
 assert len([r for r in q if not r['failed']])==27
 hits=read('report/gap.csv')
 assert {s['k']for s in hits if float(s['min_gap_mm'])<=0}=={'D01B5'}
 assert all(float(s['tool_warp'])==0 and float(s['tool_slip'])==0 for s in hits)
 assert sum(r['set']=='new20'for r in q)==20
 hashes=get('report/input_sha.json')
 for r in q:
  k=r['k']
  assert sha(P('dyn')/k/'samples.npz')==hashes[k]==r['field_sha']
  assert sha(P('dyn')/k/(k+'.k'))==r['sha']
  meta=get(P('dyn')/k/(k+'.json'))
  s=np.load(P('dyn')/k/'samples.npz')
  assert s['u'].shape==(r['nfield'],meta['impactor_node']-1,3)
  assert np.max(abs(s['time']-np.arange(r['nfield'])*.5))<1.e-8
  assert list(s['hashes'])==[get(P(f)/k/'summary.json')['h3d']for f in r['parts'].split('/')]
  assert r['step_max_us']<1 and r['added_kg']<1e-6
  assert r['end_ms']-r['field_end']<.56
  assert not r['failed'] or k=='D01B5'
  if k in test:assert r['lastcontact_ms']<r['field_end']
 info=get(P('results/direct/metrics.json'))
 for alg in ['Transolver_2x32','CrashtralLite_S']:
  root=P('results')/alg
  m=get(root/'metrics.json')
  assert m['epochs']==len(m['history'])==4
  assert m['steps_per_epoch']==sum(x['nfield']-1 for x in q if x['k'][-1]in '01234')
  assert m['validation_frames']['D01B5']==80
  assert set(m['test'])==test and '3060' in m['device']
  assert np.argmin([np.mean(s['validation'])for s in m['history']])+1==m['selected']
  assert max(c['rel']for c in get(root/'replay.json').values())<1.e-4
  assert all(sha(root/P(s).name)==h for s,h in get(root/'recovered.json').items())
  for k in test:
   tg=k[:-1];z=np.load(root/(k+'.npz'));y=np.load(P('dyn',k,'samples.npz'))['u']
   d=info[tg];n=d['n'];T=d['T'];ref=np.load(P('results/direct')/(tg+'.npz'))
   assert np.array_equal(z['truth'],y) and np.array_equal(y[:T,:n],ref['truth'])
   assert abs(rel(y[:,:n],z['pred'][:,:n])-m['test'][k]['relL2'])<.00003
   assert all(np.array_equal(np.load(P('dyn',tg+j,'samples.npz'))['xyz'][:n],ref['xyz'])for j in '0123456')
   assert next(r for r in q if r['k']==k)['lastcontact_ms']<=(T-1)*.5
   g=next(v for v in read('report/dynamic_tests.csv')if v['method']==alg and v['k']==k)
   assert abs(100*rel(y[:T,:n].astype(float),z['pred'][:T,:n])-float(g['relL2_pct']))<1.e-4
 print('28 FE, 27 released and 1 retained, 4 independent tests, 2 GPU replays, CPU baselines checked')
def check_static():
 z=np.load('results/09/test.npz')
 g=get('results/09/groups.json')
 meta=read('report/static.csv')
 assert len(meta)==54 and len([r for r in meta if r['source']=='new'])==50
 assert len(set(r['cad']for r in meta))==len(set(r['inp']for r in meta))==54
 for tag,ss in [('train','all'),('test','test'),('validation','validation')]:
  assert {r['k']for r in meta if r['split']==tag}==set(g[ss])
 assert list(z['labels'])==g['test']
 assert {k[:-1]for k in g['test']}=={'P02','P06','P18'}
 assert len(set(g['near'])&set(g['far']))==6
 for r in meta:
  d=P('phone')/(r['k']+'_L4_H30')
  assert r['sensor']==sha(d/'sensor.npy') and r['inp']==sha(d/'fe.inp')
  assert 'Job finished' in (d/'run.log').read_text() and '*ERROR' not in (d/'run.log').read_text()
  assert float(r['qmin'])>0 and abs(float(r['rf_N'])-4)<.0002
 for j,k in enumerate(g['test']):assert np.array_equal(z['truth'][j],np.load(P('phone',k+'_L4_H30','sensor.npy')))
 for name,value in get('results/09/replay.json').items():
  if name=='versions':continue
  pct=100*np.mean([rel(x,y)for x,y in zip(z['truth'],z[name])])
  assert abs(100*value-pct)<.00025
  row=next(x for x in read('report/static_models.csv')if x['model']==name)
  assert abs(float(row['new_pct'])-pct)<.00025
 print('54 FE, 50 new + 4 reused, 42/6/6 separate inputs, 6 static replays checked')
if __name__=='__main__':
 check_dyn()
 if '--dynamic' not in sys.argv:check_static()
