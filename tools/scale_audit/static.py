import sys; sys.path.insert(0,'/home/user/hidenn-study/src')
import numpy as np, scipy.sparse.linalg as sla
from hidennbench.interp.fem import QuadraticFEM
from hidennbench.products.chip_package import ChipPackage
from hidennbench.products.housing import Housing
case=sys.argv[1]; cp=ChipPackage() if case=='chip' else Housing(); mesh=cp.build_mesh()
if case=='chip': dims=cp.default_dims(5,5); free=cp.free_dofs()
else: cp.setup(); dims=cp.default_dims(4,4); free=cp.free
X=QuadraticFEM(mesh).nodes; lo=np.array([d.lo for d in dims]); hi=np.array([d.hi for d in dims]); print(case,len(mesh.nodes),len(mesh.elems),len(X),[(d.name,d.lo,d.hi) for d in dims],flush=True)
mu=lo+(hi-lo)*np.random.default_rng(100).random((6,len(dims))); U=[]
for m in mu:
    K,f=cp.assemble(m); u=np.zeros(3*len(X)); u[free]=sla.spsolve(K.tocsc(),f); U.append(u.reshape(-1,3)); print(m,np.abs(U[-1]).max(0),flush=True)
np.savez(f'/home/user/tools/tmax/audit/{case}.npz',X=X,U=np.array(U),mu=mu,xyz=mesh.nodes,tets=mesh.elems)
U=np.array(U); s=U.reshape(-1,3).std(0); r2=(U**2).reshape(-1,3).mean(0)
print('coords max',X.max(0),'sd',X.std(0)); print('u sd axis',s,'metric share',r2/r2.sum(),'per-design rms spread',np.sqrt((U**2).mean((1,2))).round(5))
