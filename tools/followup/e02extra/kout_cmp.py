import zarr,numpy as np,glob,os
def leaves(g,p=''):
    for k in sorted(g):
        v=g[k]; yield from (leaves(v,p+k+'/') if hasattr(v,'keys') else [(p+k,v)])
for i in range(201,213):
    n=f'E02_0{i}.zarr'; a=dict(leaves(zarr.open('kout/x/stores/'+n,mode='r'))); b=dict(leaves(zarr.open('received/e02_extra/zarr/'+n,mode='r')))
    out=[]
    for k in sorted(set(a)|set(b)):
        if k not in a or k not in b: out.append(k+' missing');continue
        x,y=np.asarray(a[k][...]),np.asarray(b[k][...])
        if x.shape!=y.shape: out.append(f'{k} {x.shape}/{y.shape}');continue
        if x.dtype.kind in 'fiu' and not np.array_equal(x,y):
            d=x.astype(float)-y; out.append(f'{k} {100*np.linalg.norm(d)/max(np.linalg.norm(y.astype(float)),1e-30):.3g}%')
    print(n,len(a),'arrays; differ:',out or 'none')
