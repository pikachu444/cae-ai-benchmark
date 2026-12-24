from pathlib import Path as P
import json
f=P('src/cases.json')
c=json.loads(f.read_text())
c[0].update(detcam=[1,.79,.50],caption='인서트 분해도　/　횡격판과 웹, 양쪽 접합 띠')
c[0].pop('zoom')
c[1].update(detcam=[-1.1,1.15,.86],caption='좌측 박스 분해도　/　내부 격벽과 세 연결판',body='좌우 박스의 기존 판재 4개를 빼고 앞쪽의 작은 단면과 뒤쪽의 큰 단면을 연결했습니다. 앞쪽 연결판은 범퍼 곡면을 따라 비스듬히 잘랐습니다.')
c[1].pop('zoom')
c[2].update(body='기존 충돌빔과 양 끝 브래킷을 중공 빔 두 개와 연결 슈로 교체했습니다. 위쪽 빔의 굴곡에 맞춰 기존 폼과 고정 브래킷 자리에는 새 폼 패드를 넣었습니다.',caption='도어 내부　/　위아래 빔과 사재, 상부 폼 패드')
c[3].update(theme='두 모듈을 받치는 격벽형 트레이 설계',caption='모듈 제거　/　하부 보호판, 가로보와 중앙 격벽',detcam=[.57,-1.28,1.18])
c[4].update(caption='차체 상부　/　좌우 타워 링과 삼각 보강대',zoom=[-724,0,876,1650])
c[5].update(caption='커버 분해도　/　체결 플랜지와 점검 캡',detcam=[1.3,-.84,.41])
c[5].pop('zoom')
c[6].update(caption='분해도　/　적층 다이, 공통 덮개와 방열 핀',detcam=[.51,-1,.28])
c[7].update(caption='화면부 분해도　/　프레임과 분리형 후면 스킨',detcam=[.33,1,.34])
for i in [0,1,2,3,4,5,6,7]:
 c[i]['count']=json.load(open('work/'+c[i]['no']+'.check.json'))['solids']
f.write_text(json.dumps(c,ensure_ascii=False,indent=1))
f=P('src/view.js');s=f.read_text().replace('colors={steel','colors={pcb:0x164e52,steel').replace("if (o.detail&&!cover&&mode!='P')","if (o.detail&&!cover)").replace("if(mode=='P')return", "if (window.onlyLeft&&!o.name.startsWith('좌'))return false\n if(mode=='P')return")
s=s.replace("model.hidden?'':'none'", "model.hidden&&(mode!='P'||which>=6)&&!(mode=='A'&&which>=6)?'':'none'")
s=s.replace("if(pose=='detail'&&which==1)apart=true","""if(pose=='detail'&&[0,1,3,5].includes(which)){mode='P';apart=which!=3}
 window.onlyLeft=pose=='detail'&&which==1""").replace("pose=='detail'&&which==6","pose=='detail'&&which>=6")
s=s.replace("mesh.userData={stage,loc,name,detail,tag,delta:arr(shift),box:geo.boundingBox}","""mesh.userData={stage,loc,name,detail,tag,delta:arr(shift),box:geo.boundingBox}
   if(which==6){let d=mesh.userData.delta
    if(name.startsWith('기판 휨'))d.z=16
    else if(name=='공통 열확산 덮개'||name=='방열 핀')d.z=25
    else if(name=='상부 열전달층')d.z=11
    else if(name=='추가 메모리 다이'||name=='메모리 적층 접합부')d.z*=1.65}
   if(which==7){let d=mesh.userData.delta;d.z*=1.8}
   if(which==0&&name.includes('접합 띠'))mesh.userData.delta.z=-48
   if(which==1){let d=mesh.userData.delta;d.x=name.includes('차체')?-65:name.includes('빔 연결판')?68:name.includes('전방')?34:name.includes('후방')?-34:0;d.y=0;d.z=0}""")
s=s.replace("if(o.detail", "if(o.detail").replace("가로","가로")
s=s.replace("A와 B는 화면에 맞춰 각각 확대합니다. 04는 1모듈에서 2모듈로 확장한 설계입니다.　|　STEP 부품 ","A와 B는 각각 화면에 맞춘 배율입니다.　|　STEP 솔리드 ")
s=s.replace("cover=apart=cut=false;reset();refresh()", "cover=apart=cut=false;$('sbar').value=0;reset();refresh()")
f.write_text(s)
f=P('src/view.html');f.write_text(f.read_text().replace('성능 비교 항목','추후 비교할 항목'))

