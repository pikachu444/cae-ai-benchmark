from metrics import *
import torch
torch.set_num_threads(1)
check={}
for alg,file in [('CrashtralLite_S','lite.py'),('Transolver_2x32','trans.py')]:
 src=P('src')/file
 env={}
 exec(compile(src.read_text().split("if len(sys.argv)>1")[0],str(src),'exec'),env)
 net=env['net'];out=P('results')/alg
 info=load(out/'metrics.json')
 model=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
 net.load_state_dict(model['weights']);net.displacement_scale.copy_(model['scale']);net.eval()
 err={}
 for tag,rec in info['test'].items():
  sample=env['data'](tag)
  with torch.inference_mode():
   p=np.stack([env['predict'](sample,i).numpy()for i in range(13)])
  z=np.load(out/(tag+'.npz'));n=common_n(tag[1:3])
  a=sample[-1].numpy()
  assert np.array_equal(a,z['truth']) and np.allclose(z['pred'],p,atol=1.e-4)
  direct=np.load('results/direct/'+tag[:4]+'.npz')
  assert np.array_equal(a[:,:n],direct['truth'])
  score=rel(a[:,:n].astype(float),p[:,:n].astype(float))
  assert abs(score-rec['relL2'])<1e-5
  err[tag]=score
 check[alg]=err
 print(alg,err,flush=True)
s=P('results/09')
z=np.load(s/'test.npz')
rows=list(csv.DictReader(open('../systems_v2/work/09_designs.csv',encoding='utf-8-sig')))
x=np.array([[float(r[k])for k in ('pad_spacing_mm','reference_rail_width_mm','thickness_mm')]+[1 if r['layout']=='A'else -1]for r in rows if r['proposed_role']=='test'])
x=(x-[100,4,2,0])/[6,.65,.4,1]
assert np.array_equal(z['truth'],np.stack([np.load(P('phone')/k/'sensor.npy')for k in z['labels']]))
for subset in ('near','far','all'):
 b=np.load(s/(subset+'.npz'))
 net=torch.nn.Sequential(torch.nn.Linear(4,48),torch.nn.Tanh(),torch.nn.Linear(48,48),torch.nn.Tanh(),torch.nn.Linear(48,len(b['basis'])))
 net.load_state_dict(torch.load(s/(subset+'.pt'),weights_only=True))
 dist=((x[:,None]-b['x0'][None])**2).sum(-1)
 assert np.min(dist)>0
 with torch.no_grad():
  for alg,coefs in [('KRR',np.exp(-.5*dist/b['hyper'][0]**2)@b['W']),('MLP',net(torch.Tensor(x)).numpy()*b['scale'])]:
   p=(coefs@b['basis']+b['mu']).reshape(z['truth'].shape)
   assert np.allclose(p,z[subset+'_'+alg],atol=1e-7)
   check[subset+'_'+alg]=float(np.mean([rel(a,r)for a,r in zip(z['truth'],p)]))
check['versions']=dict(torch=torch.__version__,numpy=np.__version__)
write('results/replay.json',check)
print('verified')
