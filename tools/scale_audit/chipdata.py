import sys; sys.path.insert(0,'/home/user/hidenn-study/src')
import numpy as np, scipy.sparse.linalg as sla, time
from hidennbench.interp.fem import QuadraticFEM
from hidennbench.products.chip_package import ChipPackage
cp=ChipPackage(); mesh=cp.build_mesh(); dims=cp.default_dims(5,5); free=cp.free_dofs(); F=QuadraticFEM(mesh)
lo=np.array([d.lo for d in dims]); hi=np.array([d.hi for d in dims]); n=int(sys.argv[1])
from scipy.stats import qmc
mu=lo+(hi-lo)*qmc.LatinHypercube(6,seed=7).random(n); U=[]; X=[]; t=time.time()
for i,m in enumerate(mu):
    K,f=cp.assemble(m); u=np.zeros(3*len(F.nodes)); u[free]=sla.spsolve(K.tocsc(),f); U.append(u.reshape(-1,3)); X.append(cp.morph(F.nodes,m[0],m[1]))
    if i%4==0: print(i,round(time.time()-t),flush=True)
np.savez('audit/chipset.npz',X=np.array(X,'f4'),U=np.array(U),mu=mu,tets=F.conn_q,part=mesh.elem_tags); print('done',flush=True)
