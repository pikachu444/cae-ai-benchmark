from metrics import *
import torch,copy,random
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
 return mesh.to(dev),params.to(dev),tc(z["u"],device=dev).float()
import platform,importlib.metadata as im
dev='cuda' if torch.cuda.is_available() else 'cpu'
def sync():
 if dev=='cuda':torch.cuda.synchronize()
def footprint():
 return float(torch.cuda.max_memory_allocated()/2**20) if dev=='cuda' else None
def build(key):
 if key=='CrashtralLite_S':
  model=CrashtralLite(size='S',checkpointing=False)
 elif key=='Transolver_2x32':
  from physicsnemo.models.transolver import Transolver
  from crashbench.models.baselines.surrogates import _Baseline,_LATENT
  class Small(_Baseline):
   def _backbone(self,features,checkpointing):
    return Transolver(functional_dim=features-3,embedding_dim=3,out_dim=_LATENT,n_layers=2,n_hidden=32,n_head=4,slice_num=8,use_te=False,activation_checkpointing=False)
  model=Small('transolver',False)
  model.register_buffer('displacement_scale',torch.full((3,),30.))
 else:raise ValueError(key)
 return model.to(dev)
def predict(net,s,j):
 mesh,x,y=s
 return net(mesh,x,torch.tensor([j*.5],device=dev))['displacement'][:y.shape[1]]*net.displacement_scale
def evaluate(net,k,s,dest=None):
 net.eval()
 y=s[-1].detach().cpu().numpy();n=common_n(k[1:3])
 with torch.inference_mode():
  sync();t=clock()
  p=torch.stack([predict(net,s,j)for j in range(len(y))])
  sync();dt=(clock()-t)*1.e3
  p=p.cpu().numpy()
 assert np.isfinite(p).all()
 if dest:np.savez_compressed(dest/(k+'.npz'),pred=p,truth=y,time=np.arange(len(y))*.5)
 return dict(**dynmetrics(y,p,n),inference_ms=dt,frames=len(y),per_frame_ms=dt/len(y),early_L2=rel(y[:13,:n],p[:13,:n]),post6_L2=rel(y[13:,:n],p[13:,:n]),maxnorm_true=float(np.linalg.norm(y,axis=2).max()),maxnorm_est=float(np.linalg.norm(p,axis=2).max()))
def tags(part):return [r['label']for r in csv.DictReader(open('dyn/manifest.csv')) if r['split']==part]
def process(key,mode):
 print(time.ctime(),key,dev,mode,flush=True)
 net=build(key)
 if mode=='check':
  net.eval()
  with torch.inference_mode():
   for k in ['D01A0','D02B0']:
    s=data(k)
    out=predict(net,s,12)
    assert out.shape==s[-1][12].shape and torch.isfinite(out).all()
    print(k,list(out.shape),footprint(),flush=True)
  return
 dest=P('results')/key
 if mode=='replay':
  model=torch.load(dest/'best.pt',weights_only=True,map_location=dev)
  net.load_state_dict(model['weights']);net.displacement_scale.copy_(model['scale'])
  net.eval();checks={}
  with torch.inference_mode():
   for k in tags('test'):
    s=data(k);z=np.load(dest/(k+'.npz'));assert np.array_equal(s[-1].cpu().numpy(),z['truth'])
    pred=torch.stack([predict(net,s,j)for j in range(len(s[-1]))]).cpu().numpy()
    checks[k]=dict(rel=rel(z['pred'],pred),abs_max_mm=float(abs(z['pred']-pred).max()))
  print('replayed',checks,flush=True)
  write(dest/'replay.json',checks)
  return
 assert mode=='train'
 hashes=load('input_sha.json')
 assert len(hashes)==28
 for k,h in hashes.items():assert hashlib.sha256(P('dyn',k,'samples.npz').read_bytes()).hexdigest()==h
 assert len(tags('train'))==20 and len(tags('validation'))==4 and len(tags('test'))==4
 dest.mkdir(parents=True,exist_ok=False)
 train={k:data(k)for k in tags('train')};valid={k:data(k)for k in tags('validation')}
 # Select epochs within the time domain supported by every training trajectory of this geometry.
 validation_frames={}
 for key_v,(mesh,param,seq) in valid.items():
  limit=min(len(b[-1])for k,b in train.items() if k[:4]==key_v[:4])
  valid[key_v]=(mesh,param,seq[:limit]);validation_frames[key_v]=min(len(seq),limit)
 net.displacement_scale.copy_(torch.stack([(s[-1]**2).mean((0,1))for s in train.values()]).mean(0).sqrt().clamp(min=1));scale=net.displacement_scale
 steps=[(k,j)for k in train for j in range(1,len(train[k][-1]))]
 # One pass over every nonzero field frame. Equal total weight per FE case.
 weight={k:len(steps)/(len(train)*(len(s[-1])-1))for k,s in train.items()}
 lite=key=='CrashtralLite_S';epochs=4
 opt=torch.optim.AdamW(net.parameters(),lr=.00035 if lite else .0014,weight_decay=.005)
 sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0004 if lite else .0016,total_steps=len(steps)*epochs,pct_start=.10)
 sync();t0=clock();best=1e99;history=[]
 for ep in range(1,epochs+1):
  random.shuffle(steps);loss=[];net.train()
  for it,(k,j)in enumerate(steps,1):
   opt.zero_grad(set_to_none=True)
   s=train[k];p=predict(net,s,j)
   L=weight[k]*(((p-s[-1][j])/scale)**2).mean()
   L.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step();sched.step()
   loss.append(L.item())
   if it%300==0:print(time.ctime(),ep,it,'/',len(steps),round(np.mean(loss),6),round(clock()-t0,2),footprint(),flush=True)
  val=[evaluate(net,k,s)['relL2']for k,s in valid.items()]
  history.append(dict(epoch=ep,loss=float(np.mean(loss)),validation=val))
  print(history[-1],flush=True)
  write(dest/'epochs.json',history)
  if np.mean(val)<best:best=np.mean(val);bestep=ep;beststate=copy.deepcopy(net.state_dict())
 sync();train_s=clock()-t0;peak=footprint()
 net.load_state_dict(beststate)
 torch.save(dict(weights={k:v.detach().cpu()for k,v in beststate.items()},scale=scale.cpu()),dest/'best.pt')
 test={}
 for k in tags('test'):
  test[k]=evaluate(net,k,data(k),dest)
  print(k,test[k],flush=True)
 hardware=torch.cuda.get_device_name()if dev=='cuda'else platform.processor()
 write(dest/'metrics.json',dict(train_s=train_s,epochs=epochs,selected=bestep,steps_per_epoch=len(steps),validation_frames=validation_frames,history=history,test=test,peak_gpu_MiB=peak,full_peak_MiB=footprint(),torch=str(torch.__version__),cuda=torch.version.cuda,device=hardware,python=platform.python_version(),physicsnemo=im.version('nvidia-physicsnemo')if not lite else None,n_params=sum(p.numel()for p in net.parameters())))
 print(time.ctime(),'FINISHED',key,bestep,train_s,flush=True)
if __name__=='__main__':process(sys.argv[1],sys.argv[2])
