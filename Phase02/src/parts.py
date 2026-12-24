import pickle, numpy as np, collections,os
def load(tag):
 with open('build/'+tag+'.pkl','rb') as f:return pickle.load(f)
def shell(a):
 if a.shape[1]==4:return a
 q=np.concatenate([a[:,j] for j in [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]])
 k=np.sort(q,axis=1)
 keep=(1+np.count_nonzero(k[:,1:]!=k[:,:-1],axis=1))>=3
 q=q[keep]
 k=np.sort(np.where(np.column_stack([np.zeros(len(q),bool),np.diff(np.sort(q,axis=1),axis=1)==0]),-1,np.sort(q,axis=1)),axis=1)
 _,i,c=np.unique(k,axis=0,return_counts=True,return_index=True)
 return q[i[c==1]]
def surface(q):
 f=np.concatenate([q[:,[0,1,2]],q[:,[0,2,3]]])
 f=f[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,2]!=f[:,0])]
 e=np.stack([q,np.roll(q,-1,axis=1)],axis=-1).reshape(-1,2)
 e=np.unique(np.sort(e[e[:,0]!=e[:,1]],axis=1),axis=0)
 return f,e
def fe(xyz,a):
 q=shell(a);u,idx=np.unique(q,return_inverse=True)
 tri,lines=surface(idx.reshape(q.shape))
 assert len(tri)>0 and np.isfinite(xyz[u]).all()
 return xyz[u],tri,lines
rail={'레일 내판':[166],'레일 외판':[168],'내부 보강판':[177,178,179],'연결판':[157,165,167,119],'마운트·브래킷':[39,40,57,416,417]}
bump={'범퍼 빔':[132],'빔 브래킷':[133,134],'좌우 박스':[121,122,138,142],'엔드 플레이트':[115,119,120,123,135,136,137,141],'커버 마운트':[83,126,129],'외장 커버':[3]}
door={'도어 내판':[320,806],'도어 외판':[322],'충돌 방지 빔':[532,533,537],'프레임·보강판':[525,534,535,536,538,539,544,545,547],'힌지·래치':[541,542,566,822,823,826,827,973],'윈도 기구':[585,586,587,588,589,590,591,592,593,594],'창유리':[407],'폼·트림':[540,543,879,880,890,922,923]}
front={'범퍼·브래킷':[132,133,134,83,126,129],'크래시박스':bump['좌우 박스']+bump['엔드 플레이트'],'종방향 레일':[13,20,21,22,39,40,57,155,156,157,163,164,165,166,167,168,177,178,179,259,260,268,269,270,416,417],'라디에이터 프레임':[61,72,73,74,78,81,82,139,144,145,148,149,161,162,204],'쇼크 타워·휠하우스':[1,5,9,15,24,41,55,59,98,159,160,174,176,341,380],'상부 프레임':[97,108,116,117,118,130,131,140,169,180],'대시·카울':[19,25,26,28,29,99,109,112,114,128,170,171,172,175,245,253,285,291,395,402,450,451],'서브프레임':[47,51,329,330,331,332,333,334,335,336,337,338,339,388],'외장 패널':[3,191,352,100,190]}
def cars():
 xyz,parts,faces,beams=load('yaris')
 for tag,groups in zip(('01','02','03','05'),(rail,bump,door,front)):
  seen=set();objs=[];allnodes=[];used=set()
  for g,ids in groups.items():
   for i in ids:
    pid=i+2000000
    assert pid not in used;used.add(pid)
    nm,mid=parts[pid];a=faces[pid]
    v,f,e=fe(xyz,a);allnodes.append(a.ravel());seen.add(mid)
    objs.append((g,nm,v,f,e,dict(id=pid,material=mid,n=len(a),kind='shell' if a.shape[1]==4 else 'solid')))
  nd=np.unique(np.concatenate(allnodes))
  print(tag,len(objs),len(nd),sum(x[5]['n'] for x in objs),len(seen))
  yield tag,objs,dict(nodes=len(nd),elements=sum(x[5]['n'] for x in objs),materials=len(seen))
def chip():
 xyz,es=load('chip');out=[]
 for m,n in [(1,'솔더 범프'),(2,'실리콘 칩'),(3,'언더필'),(4,'기판')]:
  a=np.array(es[m,1,20])
  v,f,e=fe(xyz,a[:,:8]);v=v[:,[0,2,1]]
  v[:,1]*=-1
  out.append((n,'MAT '+str(m),v,f,e,dict(id=m,material=m,n=len(a),kind='solid90')))
 return out,dict(nodes=57134,elements=16558,materials=4)
if __name__=='__main__':
 for t,o,m in list(cars())+[('07',*chip())]:
  with open('build/'+t+'.pkl','wb') as f:pickle.dump((o,m),f)
