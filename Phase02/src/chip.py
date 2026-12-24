import numpy as np,zipfile,collections,pickle
z=zipfile.ZipFile('raw/chip.zip')
cdb=z.read(next(n for n in z.namelist() if n.endswith('.cdb'))).decode('latin1')
ns=cdb.split('NBLOCK,6,')[1].splitlines()[2:57136]
xyz=np.zeros((57135,3),'f')
for n in ns:xyz[int(n[:9])]=[float(n[i:i+20].strip() or '0') for i in [27,47,67]]
lines=iter(cdb.split('EBLOCK,19,')[1].splitlines()[2:])
e=collections.defaultdict(list)
for i in range(16558):
 a=list(map(int,next(lines).split()))
 while len(a)<11+a[8]:a+=list(map(int,next(lines).split()))
 assert len(a)==11+a[8]
 e[(a[0],a[1],a[8])].append(a[11:])
for k,ar in e.items():
 a=np.array(ar);p=xyz[a.ravel()];print(k,len(ar),p.min(0),p.max(0),collections.Counter(len(set(x[:8])) for x in ar),ar[0][:8])
with open('build/chip.pkl','wb') as f:pickle.dump((xyz,e),f)
