from context import *
import panel,psutil,shutil,re,numpy as np
R=panel.base
ver=commit(R); cfg=R/'conf/split.csv'
pair=[a for a in rows(cfg) if a['group']=='09train0']
assert len(pair)==2 and {a['layout']for a in pair}=={'A','B'}
def measure(d):
 meta=rd(d/'mesh.json')
 u=np.zeros((meta['nodes'],3))
 text=(d/'fe.dat').read_text()
 blocks=re.findall(r'displacements .*?time\s+([0-9.E+-]+)\s+((?:[ \t]*\d+[ \t]+[-0-9.E+]+[ \t]+[-0-9.E+]+[ \t]+[-0-9.E+]+[ \t]*\n)+)',text,re.I)
 assert blocks and float(blocks[-1][0])==1.
 vals=np.fromstring(blocks[-1][1],sep=' ').reshape(-1,4)
 assert len(vals)==len(u)
 u[vals[:,0].astype(int)-1]=vals[:,1:]
 rf=re.findall(r'total force .*?time\s+([0-9.E+-]+)\s+([0-9.E+-]+)\s+([0-9.E+-]+)\s+([0-9.E+-]+)',text,re.I)
 assert rf and float(rf[-1][0])==1 and abs(float(rf[-1][3])-2)<.001
 z=np.load(d/'mesh.npz');ids=np.unique(z['PANEL'])-1
 np.savez_compressed(d/'u.npz',u=u)
 return dict(panel_mm=float(abs(u[ids,2]).max()),rf_z_half_N=float(rf[-1][-1]),seconds=float((d/'cost.txt').read_text().split()[0]),n=len(u),deck=sha(d/'fe.inp'))
if __name__=='__main__':
 msg=R/'out/status09.md';results=[]
 for a in pair:
  key=a['key'];name=key+'_L4_H30'
  ref=rd(R/'out/meta'/(key+'.json'))
  assert ref['artifact_sha']==sha(R/ref['file'])
  for tag in (name,name+'_NL'):
   d=panel.config(tag)[-1]
   def status(s):msg.write_text('- 09 휴대폰 학습용 두 구조의 선형·NLGEOM 민감도 검사 '+str(len(results))+'/4 완료. '+s)
   if not (d/'mesh.json').exists():
    if tag==name:
     status('4층·국부 0.30 mm 메시 생성 중.');panel.make(tag)
     assert rd(d/'mesh.json')['step']==ref['artifact_sha']
    else:
     d.mkdir(parents=True,exist_ok=False);src=panel.config(name)[-1]
     shutil.copyfile(src/'mesh.npz',d/'mesh.npz')
     content=(src/'fe.inp').read_text()
     assert content.count('*STEP\n*STATIC\n')==1
     (d/'fe.inp').write_text(content.replace('*STEP\n*STATIC\n','*STEP,NLGEOM,INC=60\n*STATIC\n0.25,1.,0.0001,0.5\n'))
     dump(d/'mesh.json',dict(rd(src/'mesh.json'),tag=tag,inp=sha(d/'fe.inp')))
   if not(d/'run.log').exists():
    while psutil.virtual_memory().available<4900*1024**2 or subprocess.run(['tmux','has-session','-t','=cae-v2-pstream'],stderr=-3).returncode==0:
     status('Oracle의 가용 메모리와 p 세분화 계산 종료 대기.');time.sleep(90)
    cfgdata=dict(split=sha(cfg),solver=sha(P(shutil.which('ccx'))),gmsh=panel.g.__version__,mesh=sha(d/'mesh.npz'),input=sha(d/'fe.inp'),tag=tag)
    dump(d/'run.json',dict(config=cfgdata,config_sha256=hashlib.sha256(json.dumps(cfgdata,sort_keys=True).encode()).hexdigest(),commit=ver,at=now()))
    status('계산 중.');panel.solve(tag)
   assert 'Job finished' in (d/'run.log').read_text()
   y=measure(d);dump(d/'result.json',y);results.append(dict(tag=tag,**y));print(now(),tag,y,flush=True);status('하중·지지 반력 확인.')
 table(R/'out/panel.csv',results)

