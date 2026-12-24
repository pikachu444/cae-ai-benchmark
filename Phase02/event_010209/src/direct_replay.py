from direct import *
def replay():
 meta=load(dest/'metrics.json');checks={}
 for tag,r in meta.items():
  q=np.load(dest/(tag+'.npz'))
  data=[case(tag+str(i))for i in range(7)]
  n=r['n'];T=r['T'];xt=flags(data[6][0]['params'])
  assert np.array_equal(q['truth'],data[6][1]['u'][:T,:n])
  X=np.stack([flags(d['params'])for d,z in data[:5]])
  W=weight(X,xt[None],*r['direct']['params'])
  y=np.stack([z['u'][:T,:n]for _,z in data[:5]]).astype(float)
  yp=(W@y.reshape(5,-1)).reshape(y.shape[1:])
  assert np.allclose(yp,q['pred'])
  ar=ar_apply(q,xt,T);step=ar_apply(q,xt,T,q['truth'])
  assert np.allclose(ar,q['rollout'])and np.allclose(step,q['one_step'])
  phases_pred=np.concatenate([w@q['train_peaks'][:,ids] for w,ids in zip(q['wstage'],[[0,1],[2,3],[4,5,6]])])
  assert np.allclose(phases_pred,q['phase_pred'])
  assert abs(phases(phases_pred)['peak_kN']-r['predicted']['peak_kN'])<1.e-6
  tr=[force_data(tag+str(i))for i in range(5)]
  pred=q['wf']@np.stack([np.interp(q['fine'],a,b)for a,b,_ in tr])
  assert np.allclose(pred,q['pred_force'])
  checks[tag]=dict(direct_L2=rel(q['truth'],yp),ar_L2=rel(q['truth'],ar),step_L2=rel(q['truth'][1:],step[1:]),peak_kN=phases(phases_pred)['peak_kN'])
  print('checked',tag,checks[tag],flush=True)
 write(dest/'replay.json',checks)
if __name__=='__main__':replay()

