import make as m, numpy as np, re,zipfile,sys,collections,pickle
d=m.out/'work/options'
def field(s):
 try:return float(s)
 except:return float(re.sub(r'(?<=\d)(?=[+-])','e',s))
def read(key):
 z=zipfile.ZipFile(d/(key+'.zip'));txt=z.read(z.namelist()[0]).decode('latin1');lines=txt.splitlines()
 pts={};comp={};names={};iswash=key=='Washing_Machine'
 if iswash:
  for cid,seq in re.findall(r'\$HMMOVE +(\d+)\r?\n((?:\$ [^\n]*\n)+)',txt):
   for a,b in re.findall(r'(\d+)(?:\s*THRU\s*(\d+))?',seq.replace('$',' ')):
    for j in range(int(a),int(b or a)+1):comp[j]=int(cid)
 names={int(cid):name for cid,name in re.findall(r'\$HMNAME COMP +(\d+)"([^"]+)"',txt)}
 data=collections.defaultdict(dict);c=collections.Counter()
 faces={'CHEXA':[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],'CTETRA':[(0,2,1),(0,1,3),(1,2,3),(2,0,3)],'CPENTA':[(0,2,1),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)],'CQUAD4':[(0,1,2,3)],'CTRIA3':[(0,1,2)]}
 for i,s in enumerate(lines):
  k=s[:8].strip()
  if k=='CORD2C':
   a,b,cp=np.array([field(s[j:j+8]) for j in range(24,72,8)]+[field(lines[i+1][j:j+8]) for j in range(8,32,8)]).reshape(3,3)
   unit=lambda x:x/np.linalg.norm(x)
   ez=unit(b-a);ey=unit(np.cross(ez,cp-a));ex=unit(np.cross(ey,ez));origin=a.copy()
  if k=='GRID':
   xyz=[field(s[j:j+8]) for j in [24,32,40]]
   if s[16:24].strip():
    assert s[16:24].strip()=='1'
    r,theta,z=xyz
    xyz=origin+r*(np.cos(np.radians(theta))*ex+np.sin(np.radians(theta))*ey)+z*ez
   pts[int(s[8:16])]=xyz;continue
  if k not in faces:continue
  eid=int(s[8:16]);pid=int(s[16:24]);cid=comp.get(eid,0) if iswash else pid
  c[cid]+=1
  if k=='CHEXA':s=s[:72]+lines[i+1][8:24]
  idx=[int(s[j:j+8]) for j in range(24,24+{'CHEXA':64,'CTETRA':32,'CPENTA':48,'CTRIA3':24,'CQUAD4':32}[k],8)]
  t=data[cid]
  for face in faces[k]:
   ar=tuple(idx[h] for h in face);ks=tuple(sorted(ar))
   if ks in t: del t[ks]
   else:t[ks]=ar
 print(key,len(pts),len(names),sum(c.values()))
 out=[]
 for k,t in sorted(data.items()):
  f=np.array([tri for ar in t.values() for tri in ([ar] if len(ar)==3 else [ar[:3],(ar[0],ar[2],ar[3])])])
  ids,inv=np.unique(f.flatten(),return_inverse=True);v=np.array([pts[j] for j in ids])
  print(k,names.get(k,'') if iswash else '',c[k],np.round(np.r_[v.min(0),v.max(0)],3))
  out.append([k,names.get(k,str(k)),v,inv.reshape(-1,3)])
 pickle.dump(out,(d/(key+'.pkl')).open('wb'))
for k in sys.argv[1:]:read(k)
