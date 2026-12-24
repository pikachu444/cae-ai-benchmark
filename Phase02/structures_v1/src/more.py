import make as m,numpy as np,sys,pickle,json
s=m.out;d=s/'work/options';raw=lambda name:pickle.load((d/(name+'.pkl')).open('rb'))
scenes=[];config=[]
def done(n,a,b):
 k='options/'+n
 m.pack(k);scenes.append((s/'work'/(k+'.scene')).read_text())
 config.append(dict(no=n,short=n,theme='',body='',test='',note='',vars='',src='',url='',a='',b='',count=0,cam=a,detcam=b))
 m.pieces=[]
def put(k,c,v,f,d=(0,0,0),stage='C',tag='ref'):
 m.geom(stage,str(k),c,d,v,f,False,tag)
m.pieces=[]
for k,(t,v,f) in enumerate(raw('pine'),1):
 if k in [1,3,874,875,923,924]:continue
 c=('pcb' if 'PCB' in t.split('/')[-1] or k==2 or 'ZQ01_SUB_V10' in t.split('/')[-1] else 'ink' if len(f)>200 or k%4==0 else 'gold' if k%3==0 else 'steel')
 if k==598:c='copper'
 if k==871:c='navy'
 if k==872:c='teal'
 if k==873:c='mid'
 if k==887:c='steel'
 if k==919:c='blue'
 if k>887 and k!=919:c='ink'
 z=0
 if k in [871,923] or 'LCD-1809' in t:z=18
 if k==598:z=-17
 if 887<=k<=918:z=-37
 if k==919:z=-71
 put(k,c,v,f,[0,0,z],stage='B' if k==919 else 'C',tag='display' if k>870 else 'ref')
done('pine',[.55,.23,-1.3],[.92,.3,-.47])
for k,t,v,f in raw('Drop_test'):
 if k==31:continue
 c=['mid','pcb','copper','teal','gold','navy','steel','ink','teal','mid','gold','steel','mid','blue','steel','gold','brass','teal','blue','navy','gold','copper','steel'][k]
 z=[0,-4,-12,-4,4,-8,11,11,11,9,9,3,19,21,15,13,3,-13,-25,-25,-25,-25,-25][k]
 put(k,c,v,f,[0,0,z],tag='FE')
done('drop',[.42,-.28,.84],[1,-.49,.5])
for k,t,v,f in raw('Washing_Machine'):
 c={15:'steel',16:'gold',14:'copper',1:'mid',12:'teal'}.get(k,'navy' if k>20 else 'blue' if k>16 else 'copper')
 put(k,c,v*1e3,f,stage='A' if k==15 else 'C',tag='FE')
done('wash',[.6,-1.12,.77],[.55,-1.35,.32])
page=(s/'src/view.html').read_text()
for k,v in [('LICENSE',m.P('raw/three.LICENSE').read_text()),('THREE',m.P('raw/three.js').read_text()),('CONFIG',json.dumps(config)),('CODE',(s/'src/view.js').read_text()),('FALLBACK','[]'),('SCENES','['+','.join(scenes)+']')]:page=page.replace('@@'+k+'@@',v)
(d/'more.html').write_text(page)
