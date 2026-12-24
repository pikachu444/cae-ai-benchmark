from metrics import *
import torch,copy,random,resource
sys.path.insert(0,str((base/'../../../crashtral/crashbench/src').resolve()))
from crashbench.models.crashtral_lite.model import CrashtralLite
from crashbench.data import Mesh,PARAM_SCALES
torch.set_num_threads(1)
torch.manual_seed(20261220);random.seed(20261220)
def data(label):
 m,z=case(label);raw=P('dyn',label,label+'.k').read_text()
 def arr(h):
  from io import StringIO
  return np.loadtxt(StringIO(raw.split('*'+h+'\n')[1].split('*')[0]))
 coords=arr('NODE')[:,1:4];face=arr('ELEMENT_SHELL').astype(int)
 n=m['impactor_node']-1
 assert np.max(np.abs(coords[:n]-z['xyz']))<.003
 assert np.array_equal(face[:,1],m['part_id'])
 shells=face[:,2:6]-1;part=face[:,1]
 node_part=np.zeros(len(coords),dtype=np.int64);node_part[shells]=part[:,None]
 assert node_part.min()>0 and np.all(node_part[:n]!=2) and (node_part[n:]==2).all()
 weld=lambda k:torch.tensor([r[k]for r in m['connectors']])
 tc=torch.tensor
 mesh=Mesh(tc(coords-coords[:n].mean(0),dtype=torch.float32),tc(shells),tc(part),tc(m['thickness'],dtype=torch.float32),tc(node_part),tc(np.where(part==2,3,1)),weld('nodes')-1,weld('parts'),label)
 params=tc([float(m['params'].get(k,0))/s for k,s in PARAM_SCALES.items()])
 return mesh,params,tc(z['u']).float()
def predict(sample,j):
 mesh,p,y=sample
 return net(mesh,p,torch.tensor([j*.5]))['displacement'][:y.shape[1]]*net.displacement_scale
def evalcase(tag,sample,save=False):
 net.eval();y=sample[-1].numpy()
 with torch.inference_mode():
  t=clock();p=np.stack([predict(sample,j).numpy()for j in range(13)])
  dt=(clock()-t)*1000
 assert np.isfinite(p).all()
 if save:np.savez_compressed(dest/(tag+'.npz'),pred=p,truth=y)
 return dict(**dynmetrics(y,p,common_n(tag[1:3])),inference13_ms=dt)
from physicsnemo.models.transolver import Transolver
from crashbench.models.baselines.surrogates import _Baseline,_LATENT
class Small(_Baseline):
 def _backbone(self,features,checkpointing):
  return Transolver(functional_dim=features-3,embedding_dim=3,out_dim=_LATENT,n_layers=2,n_hidden=32,n_head=4,slice_num=8,use_te=False,activation_checkpointing=False)
net=Small('transolver',False)
net.register_buffer('displacement_scale',torch.full((3,),30.))
if len(sys.argv)>1 and sys.argv[1]=='inspect':
 for tag in ['D01B0','D02A0','D02B0']:
  s=data(tag);t=clock();print(tag,common_n(tag[1:3]),len(s[0].shells),len(s[0].coords),clock()-t,flush=True)
 sys.exit()
dest=P('results/Transolver_2x32');dest.mkdir(exist_ok=False)
rows=list(csv.DictReader(open('dyn/manifest.csv')))
def tags(part):return [r['label']for r in rows if r['split']==part]
train={tag:data(tag)for tag in tags('train')}
net.displacement_scale.copy_(torch.stack([(v[-1]**2).mean((0,1))for v in train.values()]).mean(0).sqrt().clamp(min=1))
scale=net.displacement_scale
opt=torch.optim.AdamW(net.parameters(),lr=0.0014,weight_decay=.005)
steps=[(k,j)for k in train for j in range(1,13)]
epochs=4
sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0016,total_steps=len(steps)*epochs,pct_start=.10)
t0=clock();best=1e9;history=[];wait=0.;valid={}
for ep in range(1,epochs+1):
 random.shuffle(steps);loss=[]
 for it,(k,j)in enumerate(steps,1):
  opt.zero_grad(set_to_none=True)
  s=train[k];p=predict(s,j)
  L=(((p-s[-1][j])/scale)**2).mean()
  L.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sched.step()
  loss.append(L.item())
  if it%60==0:print(ep,it,round(np.mean(loss),5),round(clock()-t0-wait,1),flush=True)
 t=clock()
 if not valid:
  for k in tags('validation'):
   while not P('dyn',k,'samples.npz').exists():
    assert clock()-t<400;time.sleep(2)
   valid[k]=data(k)
  wait+=clock()-t
 val=[evalcase(k,s)['relL2']for k,s in valid.items()]
 net.train()
 history.append(dict(epoch=ep,loss=float(np.mean(loss)),validation=val))
 print(history[-1],flush=True)
 if np.mean(val)<best:best=np.mean(val);bestep=ep;beststate=copy.deepcopy(net.state_dict())
train_s=clock()-t0-wait
net.load_state_dict(beststate)
torch.save(dict(weights=beststate,scale=scale),dest/'best.pt')
test={}
for tag in tags('test'):
 t=clock()
 while not P('dyn',tag,'samples.npz').exists():
  assert clock()-t<400;time.sleep(2)
 test[tag]=evalcase(tag,data(tag),True);print(tag,test[tag],flush=True)
write(dest/'metrics.json',dict(train_s=train_s,epochs=epochs,selected=bestep,history=history,test=test,rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,torch=torch.__version__,n_params=sum(p.numel()for p in net.parameters())))
