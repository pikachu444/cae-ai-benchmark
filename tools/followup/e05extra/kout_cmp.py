import zarr,numpy as np,json,glob
def leaves(g,p=''):
    for k in sorted(g):
        v=g[k]; yield from (leaves(v,p+k+'/') if hasattr(v,'keys') else [(p+k,v)])
a=dict(leaves(zarr.open('kout/x/stores/E05_0003.zarr',mode='r'))); b=dict(leaves(zarr.open('../v2/out/review10/raw/E05_tube_shape_variants/E05_0003.zarr',mode='r')))
print(set(a)^set(b),len(a))
for k in sorted(set(a)&set(b)):
    x,y=np.asarray(a[k][...]),np.asarray(b[k][...])
    if x.shape!=y.shape: print(k,x.shape,y.shape)
    elif np.array_equal(x,y): print(k,'identical')
    elif x.dtype.kind in 'fiu':
        d=x.astype(float)-y; print(k,f'{100*np.linalg.norm(d)/max(np.linalg.norm(y.astype(float)),1e-30):.3g}% max {abs(d).max():.3g}')
    else: print(k,'differs',x.dtype)
