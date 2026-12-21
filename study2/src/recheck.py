from context import *
import itertools,numpy as np,traceback
R=P(__file__).resolve().parents[1]
def design():
 # The same (u,v) groups are held back across known architectures.
 mat={'01':(-463,5,-430,5),'02':(-236,10,61,3),'09':(100,4,3.9,.46)}
 pts={'train':list(itertools.product([-1.,-.34,.34,1.],repeat=2)),
      'val':[(-.8,.45),(-.5,-.7),(.1,.8),(.5,-.45)],
      'interp':[(-1.,.34/2),(-.34,1.),(.34,-1.),(1.,-.34/2)],
      'extra':[(-1.32,.4),(1.32,-.4),(.1,-1.35),(-.1,1.35)],
      'structure':[(-.75,-.5),(-.45,.1),(.6,-.1),(.75,.55)]}
 # Only combinations of seen dimensions inside the hull, hold out cells of the grid.
 pts['interp']=[(-.34,-.34),(-.34,.34),(.34,-.34),(.34,.34)]
 pts['train']=[p for p in pts['train']if p not in pts['interp']]+[(-.7,.15),(.45,.7),(-.2,-.65),(.65,-.2)]
 ans=[]
 for k,(cx,dx,cy,dy)in mat.items():
  for split,ps in pts.items():
   for j,(u,v)in enumerate(ps):
    for arch in ('C' if split=='structure' else ('BD' if k=='01' else 'AB')):
     x,y=round(cx+u*dx,5),round(cy+v*dy,5)
     if split=='interp':assert all(any(ps2[i]==z for ps2 in pts['train'])for i,z in enumerate([u,v]))
     if split=='extra':assert max(abs(u),abs(v))>1
     z=dict(case=k,layout=arch,x=x,y=y,t_mm=2.1 if k=='09' else None,speed_ms=None if k=='09'else 10.,gauge=None if k=='09'else 1.)
     uid=hashlib.sha256(json.dumps(z,sort_keys=True).encode()).hexdigest()
     ans.append(dict(key='G'+k+uid[:7],group=k+split+str(j),split=split,geom_hash=uid,**z))
 assert len({r['key'] for r in ans})==len(ans)==180
 assert all(len({r['geom_hash']for r in ans if r['split']==k} & {r['geom_hash']for r in ans if r['split']!=k})==0 for k in pts)
 return ans
if __name__=='__main__':
 ans=design();tab=R/'conf/split.csv'
 if not tab.exists():table(tab,ans)
 assert [a['geom_hash']for a in rows(tab)]==[a['geom_hash']for a in ans]
 if len(sys.argv)==1:sys.exit()
 import geometry as dyn,handset as phone
 d=R/'out';(d/'phone/step').mkdir(exist_ok=True,parents=True);(d/'phone/work').mkdir(exist_ok=True)
 cfg=dict(sha=sha(tab),yaris=sha(R.parent/'build/yaris.pkl'),deps={p.name:sha(p)for p in [R.parent/'structures_v1/src/make.py',R.parent/'src/cad.py']})
 commitid=commit(R)
 meta=dict(commit=commitid,config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),start=now(),config=cfg)
 with (R/'run'/sys.argv[1]).open('x')as f:json.dump(meta,f)
 passed=[];seen=set();errors=[]
 for r in sorted(ans,key=lambda a:(['train','val','interp','extra','structure'].index(a['split']),a['group'][-1],a['case'])):
  key=r['key'];k=r['case'];f=d/'meta'/(key+'.json')
  try:
   if not f.exists():
    if k=='09':
     path=d/'phone/step'/(key+'.step');assert not path.exists()
     width=phone.phone(r['layout'],r['x'],r['y'],r['t_mm']);phone.m.export(key)
     volume=sum(v[3]for v in phone.m.comps);assert len(phone.m.comps)==9
     result=dict(volume_mm3=volume,solids=9,width=width)
     geom=hashlib.sha256(str([x[3:]for x in phone.m.comps]).encode()).hexdigest()
    else:
     path=dyn.build(k,key,r['layout'],r['speed_ms'],r['gauge'],[r['x'],r['y']]);deck=path.read_text()
     m=rd(path.with_suffix('.json'));result=dict(nodes=m['nodes'],quads=m['elements'],connections=len(m['connectors']))
     geom=hashlib.sha256(deck.split('*NODE\n')[1].encode()).hexdigest()
    dump(f,dict(**r,**result,mesh=geom,artifact_sha=sha(path),commit=commitid,config_sha256=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest(),file=str(path.relative_to(R))))
   a=rd(f)
   assert a['artifact_sha']==sha(R/a['file'])
   if k=='09':
    import re
    data=''.join((R/a['file']).read_text().split()).split('DATA;')[-1]
    pts=sorted(re.findall(r"CARTESIAN_POINT\(.*?,\(([^)]*)\)\)",data))
    assert len(pts)>40
    edges=sorted(re.findall(r"EDGE_CURVE\([^;]*;",data))
    assert len(edges)>40
    a['mesh']=hashlib.sha256(str((pts,edges)).encode()).hexdigest()
    a['xyz_sha']=hashlib.sha256(str(pts).encode()).hexdigest()
    assert a['xyz_sha']not in seen
    seen.add(a['xyz_sha'])
   assert a['mesh']not in seen
   seen.add(a['mesh']);passed.append(a)
   print('checked',key,k,r['split'],len(passed),flush=True)
  except Exception as ex:
   errors.append([key,repr(ex)]);traceback.print_exc()
   if len(errors)>4:break
  table(d/'verified.csv',passed)
  (d/'status.md').write_text('- 01 사이드 멤버, 02 범퍼, 09 휴대폰의 새 형상 분할 고정. 각각 학습 32, 검증 8, 미학습 치수 조합 8, 범위 밖 8, 구조 제외 4개.\n- 형상 파일 확인 '+', '.join(k+' '+str(sum(a['case']==k for a in passed))+'/60' for k in ('01','02','09'))+'. 형상 검사 보류 '+str(len(errors))+'개. 해석·예측 완료 수와 별개.')
 dump(d/'verify_errors.json',errors);assert len(passed)==180 and not errors

