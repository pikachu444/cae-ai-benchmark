from peaks import *
from quality import qcheck
import time
orig=base.parent/'pilot_010209'
rows=list(csv.DictReader(open('../systems_v2/work/09_designs.csv',encoding='utf-8-sig')))
def label(r):return 'P%02d'%int(r['pair'])+r['layout']
def check(r):
 k=label(r);d=P('phone')/(k+'_L4_H30')
 if not(d/'summary.json').exists():return
 old=orig/'phone'/k; step=orig/'phone/step'/(k+'.step') if int(r['pair']) else base.parent/'systems_v2/step'/('09'+k[-1]+'.step')
 m=get(d/'mesh.json');s=get(d/'summary.json');y=np.load(d/'sensor.npy')
 b=get(old/'ok.json');z=np.load(old/'sensor.npy')
 assert sha(step)==m['step'] and sha(d/'fe.inp')==m['inp']
 assert r['proposed_role']==b['split'] and len(m['layer_elements'])==m['layers']==4 and m['h']==2.8 and m['local']==.30
 assert abs(s['rfZ_N']-4)<.0002 and m['load_nodes']==[231,231]
 assert abs(2*sum(m['volumes'][g]for g in ('PAD','BUSH','FRAME'))-float(r['volume_mm3']))<.001
 assert len(m['centroids'])==2 and np.allclose(m['centroids'],[[8.32500799575,-17.5],[8.32500799575,-2.5]],atol=1e-5)
 assert np.isfinite(y).all()and y.shape==(37,17,3)
 assert np.max(abs(y-y[:,::-1]*[-1,1,1]))<1.e-6
 qual=get(d/'quality.json') if(d/'quality.json').exists()else qcheck(d)
 assert qual['q_min']>0
 t,mem=map(float,(d/'cost.txt').read_text().split())
 return dict(k=k,split=b['split'],source='reuse' if d.is_symlink()else'new',pitch=r['pad_spacing_mm'],width=r['reference_rail_width_mm'],thickness=r['thickness_mm'],grid_peak_um=s['grid_um'],surf_peak_um=s['peak_um'],before_um=b['sensor_peak_mm']*1000,rel_change_pct=100*np.linalg.norm(y-z)/np.linalg.norm(y),center_um=s['center_um'],rf_N=s['rfZ_N'],nodes=m['nodes'],n_elem=m['elements'],qmin=qual['q_min'],poor=qual['num_poor'],bad_frac=qual['poor_volume'],load_hash=m['load_hash'],cad=m['step'],inp=m['inp'],sensor=sha(d/'sensor.npy'),cost_sec=t,ram_MiB=mem/1024)
def refresh():
 allr=[x for x in [check(r) for r in rows]if x]
 save('static',allr)
 for thickness in ('1.6','2.0','2.4'):
  sets={r['load_hash']for r in allr if r['thickness']==thickness}
  assert len(sets)<=1,(sets,thickness)
 print(time.ctime(),'QC verified',len(allr),'new',sum(r['source']=='new'for r in allr),'worst',min(r['qmin']for r in allr),'sliver volume',max(r['bad_frac']for r in allr),flush=True)
 if len(allr)==54:
  assert len(set(x['cad']for x in allr))==len(set(x['inp']for x in allr))==54
  assert all(d['split']==e['split']for d,e in zip(allr[::2],allr[1::2]))
  return True
if __name__=='__main__':
 if '--wait' in sys.argv:
  while sum((P('phone')/(label(r)+'_L4_H30')/'summary.json').is_file()for r in rows)<54:time.sleep(10)
 assert refresh() or '--wait'not in sys.argv

