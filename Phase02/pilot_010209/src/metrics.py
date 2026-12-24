import json,csv,os,time,sys,hashlib
from pathlib import Path as P
import numpy as np
base=P(__file__).resolve().parents[1];os.chdir(base)
clock=time.perf_counter
def norm(x):return float(np.linalg.norm(x.ravel()))
def rel(y,p):return norm(p-y)/max(norm(y),1.e-20)
def scores(y,p):
 assert p.shape==y.shape and np.isfinite(p).all()
 e=p-y
 return dict(relL2=rel(y,p),vector_rms_mm=float(np.sqrt((e**2).sum(-1).mean())),max_mm=float(np.linalg.norm(e,axis=-1).max()))
def write(f,r):P(f).write_text(json.dumps(r,indent=1,ensure_ascii=False,allow_nan=False))
def load(f):return json.loads(P(f).read_bytes())
def common_n(k):
 if k=='01':return load("dyn/D01A0/D01A0.json")["impactor_node"]-1
 s=P('dyn/D02A0/D02A0.k').read_text().split('*ELEMENT_SHELL\n',1)[1].split('*',1)[0]
 return max(int(x) for l in s.splitlines()if l.strip()and l.split()[1]=='1'for x in l.split()[2:])
def case(k):
 d=P('dyn')/k;z=np.load(d/'samples.npz')
 return load(d/(k+'.json')),z
def dynmetrics(y,p,n):
 return dict(scores(y[:, :n],p[:, :n]),full_structure_relL2=rel(y,p),first_query_relL2=rel(y[1,:n],p[1,:n]),last_relL2=rel(y[-1,:n],p[-1,:n]),max_axial_mm=float(np.max(-y[:,:,2])),pred_max_axial_mm=float(np.max(-p[:,:,2])))
def summary(results):
 return {k:float(np.mean([a[k]for a in results]))for k in results[0]if type(results[0][k]) in (int,float)}
