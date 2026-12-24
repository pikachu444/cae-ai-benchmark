import numpy as np, zipfile,re,pickle
z=zipfile.ZipFile('raw/yaris.zip')
b=z.read(max(z.infolist(),key=lambda x:x.file_size)).replace(b'\r',b'')
parts={};nodes=[];shells=[];solids=[];beams=[]
for keyword in b.split(b'\n*'):
 key,_,rest=keyword.partition(b'\n')
 if key==b'PART':
  l=[x for x in rest.splitlines() if x and x[0]!=36]
  pid,sec,mat=map(int,l[1].split()[:3]);parts[pid]=(l[0].decode('latin1'),mat)
 if key==b'NODE':
  for line in rest.splitlines():
   if not line or line.startswith(b'$'):continue
   nodes.append((int(line[:8]),float(line[8:24].strip() or 0),float(line[24:40].strip() or 0),float(line[40:56].strip() or 0)))
 if key in (b'ELEMENT_SHELL',b'ELEMENT_SOLID'):
  a=np.fromstring(re.sub(b'(?m)^\\$.*$',b'',rest),dtype='i',sep=' ').reshape((-1,6 if key.endswith(b'SHELL') else 10))
  (shells if key.endswith(b'SHELL') else solids).append(a)
 if key==b'ELEMENT_BEAM':
  beams.extend([tuple(map(int,x.split()[:4])) for x in rest.splitlines() if x and x[0]!=36])
print(len(nodes),len(parts),len(beams))
a=np.array(nodes); xyz=np.full((int(a[:,0].max())+1,3),np.nan,'f');xyz[a[:,0].astype(int)]=a[:,1:]
faces={}
for elements in (np.vstack(shells),np.vstack(solids)):
 o=elements[:,1].argsort()
 for sub in np.split(elements[o],np.where(np.diff(elements[o,1])!=0)[0]+1):
  pid=int(sub[0,1]);assert pid not in faces
  faces[pid]=sub[:,2:]
with open('build/yaris.pkl','wb') as f:pickle.dump((xyz,parts,faces,beams),f,protocol=5)
with open('build/parts.txt','w') as f:
 for i,(name,mat) in parts.items():
  if i not in faces:continue
  a=faces[i];v=xyz[a.ravel()]
  print(i-2000000,name,mat-2000000,len(a),*np.rint(np.r_[v.min(0),v.max(0)]).astype(int),file=f)
