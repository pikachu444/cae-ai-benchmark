from metrics import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.font_manager import FontProperties
from matplotlib.colors import Normalize,LinearSegmentedColormap
from io import StringIO
f=plt.figure(figsize=(10.2,13.3),dpi=150,facecolor='white')
navy='#102C42';teal='#00786E';slate='#455E71';gray='#EFF4F6'
def txt(x,y,s,size=11,c=navy,b=False,ha='left'):
 font=FontProperties(fname='/usr/share/fonts/truetype/nanum/NanumBarunGothic'+('Bold' if b else '')+'.ttf')
 f.text(x,y,s,fontsize=size,color=c,fontproperties=font,ha=ha,va='center')
def box(x,y,w,h,c):
 f.add_artist(plt.Rectangle((x,y),w,h,facecolor=c,transform=f.transFigure,zorder=-2))
box(0,.897,1,.103,navy)
txt(.045,.971,'CAE   /   PHASE 02     •     독립 시험   B안',11,'#92E2D4',True)
txt(.045,.931,'해석과 예측의 차이가 큰 곳',23,'white',True)
txt(.954,.931,'01   •   02   •   09',12,'white',True,'right')
txt(.045,.875,'각 행 왼쪽 두 그림은 같은 색 범위입니다. 오른쪽은 오차가 큰 곳일수록 진한 주황색입니다.',11,slate)
cmap=LinearSegmentedColormap.from_list('u',['#d2ecee','#3eb9ae','#006681','#09213f'])
err=LinearSegmentedColormap.from_list('e',['#f9eee0','#ffc375','#f57d22','#aa290c'])
for row,tag in enumerate(['D01B','D02B','P18B']):
 top=.842-row*.246
 if row<2:
  z=np.load(f'results/direct/{tag}.npz')
  a=z['truth'][-1];p=z['pred'][-1];xyz=z['xyz']
  raw=P('dyn',tag+'6',tag+'6.k').read_text()
  cells=np.loadtxt(StringIO(raw.split('*ELEMENT_SHELL\n')[1].split('*')[0]),dtype=int)[:,2:6]-1
  cells=cells[cells.max(1)<len(xyz)]
  dims=[2,1,0]if not row else [0,2,1]
  coord=xyz[:,dims];order=np.argsort(coord[cells,2].mean(1))
  cells=cells[order];v=[np.linalg.norm(x,axis=-1)for x in (a,p,p-a)]
  unit='mm';title=['01   사이드 멤버','02   앞 범퍼'][row]
  sub=['레일 내·외판  2,772절점','범퍼 빔  2,914절점'][row]+'    /    9.25 m/s    /    6 ms'
  method='커널 회귀'
 else:
  z=np.load('results/09/test.npz');i=list(z['labels']).index(tag)
  a=z['truth'][i,:,:,2];p=z['all_KRR'][i,:,:,2]
  v=[abs(x.T)*1000 for x in (a,p,p-a)]
  title='09   휴대폰 뒤판';unit='μm';sub='패드 간격 106 mm    /    4 N    /    면외 변위 629점';method='커널 회귀'
 box(.04,top-.023,.92,.045,gray);txt(.055,top,title,14,navy,True);txt(.943,top,sub,10,slate,False,'right')
 max1=max(v[0].max(),v[1].max());max2=v[2].max()
 for j,vals in enumerate(v):
  left=.046+.31*j
  txt(left+.143,top-.046,['유한요소 해석',method+' 예측','절대 오차' if row==2 else '변위 벡터 오차'][j],11,teal if j==1 else navy,True,'center')
  ax=f.add_axes([left,top-.168,.287,.108]);ax.axis('off')
  cm=cmap if j<2 else err;norm=Normalize(0,max1 if j<2 else max2)
  if row==2:ax.imshow(vals,origin='lower',cmap=cm,norm=norm,aspect='equal',interpolation='nearest')
  else:
   ax.set_aspect('equal')
   poly=PolyCollection(coord[cells,:2],facecolors=cm(norm(vals[cells].mean(1))),linewidths=.055,edgecolors='#132E4133')
   ax.add_collection(poly);ax.autoscale_view();ax.margins(.01)
  txt(left+.143,top-.185,'최대  %.2f %s'%(vals.max(),unit),10,slate,False,'center')
 for left,w,cm,m in [(.09,.46,cmap,max1),(.706,.193,err,max2)]:
  bar=f.add_axes([left,top-.211,w,.007]);bar.imshow(np.linspace(0,1,128)[None,:],cmap=cm,aspect='auto');bar.axis('off')
  txt(left-.007,top-.207,'0',8,slate,False,'right');txt(left+w+.007,top-.207,'%.2f'%m,8,slate)
box(0,0,1,.111,navy)
txt(.045,.085,'읽는 법',11,'#92E2D4',True)
txt(.045,.058,'충돌 그림은 초기 형상 위에 6 ms 시점의 변위 크기를 표시했습니다. 보강부와 충돌체는 비교 영역에서 제외했습니다.',10,'white')
txt(.045,.032,'휴대폰은 뒤판 안쪽에서 측정한 면외 변위의 절댓값입니다. 실험값과 대조하기 전의 설계 검토용 결과입니다.',10,'white')
f.savefig('results/fields.png',dpi=160)
f.savefig('results/check.png',dpi=63)
