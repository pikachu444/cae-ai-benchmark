from context import *
import resource,numpy as np,scipy,scipy.sparse as sp
from scipy.sparse.linalg import spsolve
d=P(sys.argv[1]);cfg=rd(d/'matrix.json');assert sha(d/'K.npz')==cfg['K'] and sha(d/'load.npy')==cfg['rhs']
resource.setrlimit(resource.RLIMIT_AS,(4300*1024**2,4300*1024**2))
record(d/'solve',dict(matrix=cfg,scipy=scipy.__version__))
a=sp.load_npz(d/'K.npz');b=np.load(d/'load.npy')
u=spsolve(a,b,**cfg['ordering'])
res=np.linalg.norm(a@u-b)/np.linalg.norm(b)
assert res<1e-6
with (d/'v.npy').open('xb')as f:np.save(f,u)
dump(d/'solve/metrics.json',dict(residual=res,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,u=sha(d/'v.npy')))
