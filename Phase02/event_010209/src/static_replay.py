from metrics import *
import torch
torch.set_num_threads(1)
check={}
s=P('results/09')
z=np.load(s/'test.npz')
rows=list(csv.DictReader(open('../systems_v2/work/09_designs.csv',encoding='utf-8-sig')))
x=np.array([[float(r[k])for k in ('pad_spacing_mm','reference_rail_width_mm','thickness_mm')]+[1 if r['layout']=='A'else -1]for r in rows if r['proposed_role']=='test'])
x=(x-[100,4,2,0])/[6,.65,.4,1]
assert np.array_equal(z['truth'],np.stack([np.load(P('phone')/(k+'_L4_H30')/'sensor.npy')for k in z['labels']]))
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
write('results/09/replay.json',check)
print('verified')
