import make as m,sys
from pathlib import Path as P
s=P(m.out/'src/make.py').read_text()
def sub(a,b,t=''):
 global s
 j=s.index(a);k=s.index(b,j);s=s[:j]+t+s[k:]
def strip_after_a(a,b):
 return s[s.index(a):s.index(b,s.index(a))]
foot={}
exec(strip_after_a(' # exterior rim',' base=prism').replace(' # exterior rim',' # extraction').replace('\n ','\n').strip(),{**m.__dict__,'v':m.source('06')[0][-1][2],'f':m.source('06')[0][-1][3]},foot) if False else None
env=dict(vars(m),v=m.source('06')[0][-1][2],f=m.source('06')[0][-1][3])
import textwrap
exec(textwrap.dedent(strip_after_a(' # exterior rim',' base=prism')),env)
rim=env['poly'].tolist()
pts=[((a.min(0)+a.max(0))/2).tolist() for a in env['loops'][2:]]
exec(textwrap.dedent(strip_after_a(' cfg=configparser',' assert len(data)')),env)
sub('"""Phase 02','from OCP.gp','''"""Rebuild the concept STEP solids in a new directory. Unit: mm.
Run python rebuild.py [case numbers ...] with numpy and cadquery-ocp-novtk.
01–03 and 05 use hard points from CCSA Yaris. 04 and 08 use FreeTwinEV and Framework envelopes.
06 includes a sampled flange boundary from the Altair SimLab training example.
07 uses the STAMP2.5D MultiGPU footprint table. See README for attribution and limits.
This generator does not import the original assemblies, perform FEA or run learning.
"""
from pathlib import Path as P
import sys,math,itertools,json,csv,tempfile
import numpy as np
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
def subs(shape,kind):
 ex=TopExp_Explorer(shape,kind)
 while ex.More():
  yield ex.Current()
  ex.Next()
''')
sub(' vv,ff=triang',' comps.append')
sub(' pieces.append','def one():',' return s\n')
for i in [1,2,3,5]:s=s.replace(' car('+str(i)+')\n','')
sub(' # copies of',' y=-9.5')
sub(' original=source',' base=prism',' # Sampled flange outline and ten mounting centres, XZ plane.\n poly='+str(rim)+'\n')
sub(' for l in loops[2:]:','  p=V([x,-60,z])',' for x,z in '+str(pts)+':\n')
sub(' cfg=configparser',' assert len(data)',' # x, y, width, height, reference power\n data='+str(env['data'])+'\n')
sub(' groups=json.load',' # x +/-148')
s=s[:s.index('def pack(')]+"""if __name__=='__main__':
 if not __debug__:raise RuntimeError('Run Python with assertions enabled')
 cases=list(dict.fromkeys(map(int,sys.argv[1:]))) or list(range(1,9))
 if not all(1<=i<=8 for i in cases):raise ValueError('Expected case numbers 1 through 8')
 out=P(tempfile.mkdtemp(prefix='CAE-8-',dir='.')).resolve()
 print('Output',out,flush=True)
 for d in ['step','work']:(out/d).mkdir()
 for cid in cases:
  comps=[]
  [one,two,three,four,five,six,seven,eight][cid-1]()
  export('%02d'%cid)
"""
(m.out/'step/rebuild.py').write_text(s)
