from variants import BASE,m,phone,tub
import numpy as np,json,pickle
def add(k,f):
 a=[]
 for typ in 'AB':
  f(typ)
  for st,name,col,shift,det,v,tri,tag in m.pieces:
   a.append((typ,name,col,shift,det,v,tri,tag))
 m.pieces=a
add(9,phone)
for k,(t,v,f) in enumerate(pickle.load((BASE.parent/'structures_v1/work/options/pine.pkl').open('rb')),1):
 if k in [1,3,874,875,923]:continue
 c='pcb' if k==2 or 'ZQ01_SUB_V10' in t.split('/')[-1] else 'ink' if len(f)>200 or k%4==0 else 'gold' if k%3==0 else 'steel'
 name=t.split('/')[-1]
 c={598:'copper',871:'navy',872:'blue',873:'mid',887:'steel',919:'mid',888:'navy',924:'gold'}.get(k,c)
 name={598:'배터리',2:'메인 보드',871:'터치 패널',872:'수지 프레임',873:'전면 금속 프레임',887:'내부 커버',919:'배터리 커버',888:'카메라 렌즈'}.get(k,name)
 delta=[0,0,-38 if k==919 else -19 if k==887 or k==924 else 0]
 m.geom('C',name,c,delta,v,f,k in (919,887,924),'display' if k>870 else 'ref')
m.pack('09')
add(10,tub)
for k,v,f,p in pickle.load((BASE/'work/tub.pkl').open('rb')):
 domain=int(p[0]) if len(p) else 0
 if k==1:
  # Six cabinet panels and rolled edges. Recover only the bottom field for rail comparison.
  a=v[f];mid=a.mean(1)
  mask=(a[:,:,2]<.001).all(1)
  rem=(mid[:,2]>859)|(mid[:,1]<39.999)|(mid[:,0]<39.999)
  for name,j,tag in [('하부 판',mask,'base'),('우측·후면과 하부 테두리',~mask & ~rem,'cab'),('전면·상판·좌측',~mask & rem,'shell')]:
   u,g=np.unique(f[j].flatten(),return_inverse=True)
   m.geom('C',name,'mid' if tag=='base' else 'steel',[0,0,0],v[u],g.reshape(-1,3),False,tag)
  continue
 if domain<=4: g='foot';c='ink';name='외함 받침'
 elif domain in [5,15,16]:g='tub';c='teal';name='외조'
 elif domain==8:g='drum';c='steel';name='회전 내통'
 elif domain==13:g='weight';c='copper';name='편심 세탁물'
 elif domain==14:g='motor';c='gold';name='모터'
 elif domain in [6,7,21,22]:g='seat';c='blue';name='하부 고정부'
 elif domain in [9,10,19,20]:g='strut';c='blue';name='실린더'
 else:g='strut';c='gold';name='피스톤'
 m.geom('C',name+' · '+str(domain),c,[0,-425 if g in ('drum','weight') else 0,0],v,f,False,g)
m.pack('10')

