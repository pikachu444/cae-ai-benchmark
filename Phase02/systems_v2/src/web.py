from pathlib import Path as P
import base64,json,os
os.chdir(P(__file__).resolve().parents[1])
src=P('../structures_v1/src')
cfg=[
dict(no='09',short='휴대폰　·　선정',theme='현장용 휴대폰의 후면 거치대',src='PINE64  /  PinePhone 제조사 STEP',url='https://pine64.org/2026/07/25/pinephone3dfiles_2026/',a='평행 레일 두 개와 가로보',b='모서리로 뻗는 사선 지지대',body='거치대에 휴대폰을 고정할 때 뒤판이 덜 휘도록 하중을 분산하는 문제입니다. 동일한 부시 4개와 패드 4개를 쓰고 프레임 체적을 맞췄습니다.',vars='패드 중심 간격 94~106 mm · 레일 폭 3.3~4.6 mm · 두께 1.6~2.4 mm',test='같은 거치 하중과 방향에서 뒤판의 면외 변위와 접합부 가장자리의 벌어짐을 mm로 비교합니다. 원본과 A·B를 구분해 표시했습니다.',note='PinePhone은 제조사 형상을 썼습니다. 거치대는 자체 제안입니다. 뒤판 클립과 접착층, 체결 깊이, 광학·무선 영향, 사용 하중은 검토 전입니다.',cam=[.22,.48,-1.45],detcam=[.95,.28,-.53],orig=[.31,.54,-1.35],count=9),
dict(no='10',short='드럼세탁기　·　후보',theme='수평축 드럼세탁기의 바닥 보강',src='COMSOL 6.3  /  Vibration in a Washing Machine Assembly',url='https://www.comsol.com/model/vibration-in-a-washing-machine-assembly-19957',a='좌우 연결 보 2개',b='앞뒤 연결 보 2개',body='하부 지지점 네 곳으로 전달되는 진동을 줄이는 문제입니다. 같은 판재 체적으로 보강 방향을 바꾸고, 외함의 바닥면과 받침 위치는 유지합니다.',vars='단면 높이 8~11 mm · 판 두께 0.8~1.2 mm · 좌우 보 폭 42~46 mm',test='같은 편심 질량과 회전 속도 이력에서 외함의 진동 변위와 최대 발생 시점, 외조와 외함의 최소 간격을 비교합니다.',note='원본의 외함은 유연하고 내통·외조는 강체입니다. 드럼 자체의 변형은 예측 대상에서 제외합니다. 실물 제품의 문·실링·배관과 용접은 표현하지 않았습니다.',cam=[.37,-.63,-1.2],detcam=[-.64,-1.2,.45],orig=[-.6,-1.4,.65],count=2)]
P('work/cfg.json').write_text(json.dumps(cfg,ensure_ascii=False))
s=(src/'view.html').read_text().replace('repeat(8,1fr)','repeat(2,1fr)').replace('repeat(4,1fr)','repeat(2,1fr)').replace('A 기준','A안').replace('B 변경','B안').replace('<button data-v="AB">','<button data-v="R">원본</button><button data-v="AB">').replace('<button data-v="P">설계 CAD</button>','').replace('상세 보기','조립체 전체').replace('>변경 구조<','>부품 구분<').replace('>기준 부품<','>원본 부품<').replace('구조 설계 검토','09 선정 · 10 후보').replace('구조 변경 검토','휴대폰과 수평축 드럼세탁기').replace('조립체 전체','설계 부품만')
j=(src/'view.js').read_text()
def sub(a,b,t):
 global j
 start=j.index(a);end=j.index(b,start)
 j=j[:start]+t+j[end:]
j=j.replace('let equal=false','let equal=true')
sub(" $('bn').textContent=mode"," $('cover').classList.toggle", """ $('bn').textContent=mode=='R'?(which?'수평축 드럼과 현가장치':'PinePhone 원본 조립체'):model.b
 $('bc').firstElementChild.textContent=mode=='R'?'원본':'B'
 $('fine').textContent='길이 단위 mm　·　A와 B는 자체 설계안　·　해석 및 학습 전　·　검토를 위해 일부 부품을 숨기고 색을 입혔습니다.'
 $('cover').style.display=detailActive?'none':''
 $('cover').textContent=which?(mode=='R'?(cover?'외함 패널 숨기기':'외함 패널 표시'):(cover?'바닥만 보기':'장착 위치')):(cover?'뒤판 닫기':'뒤판 열기')
 $('detail').style.display=mode=='R'?'none':''
 $('detail').textContent=detailActive?'조립체 복원':'설계 부품만'
""")
j=j.replace("$('apart').disabled=mode=='A'","$('apart').disabled=false")
sub(" if (o.detail","function locate", """ if(o.tag=='CAD')return mode!='R'&&o.stage==side
 if(detailActive)return false
 if(!which)return !cover||!o.detail
 if(mode=='R')return cover||o.tag!='shell'
 if(cover)return o.tag!='shell'
 return ['foot','base','seat'].includes(o.tag)
}
""")
j=j.replace("for (let o of objects)o.position.copy(o.userData.loc).addScaledVector(o.userData.delta,apart?1:0)", """for(let o of objects){
  const d=o.userData
  const move=which?(mode=='R'?d.tag!='CAD':d.tag=='CAD'):true
  o.position.copy(d.loc).addScaledVector(d.delta,apart&&move?1:0)
  if(!which&&d.tag=='CAD'&&apart)o.position.z-=42
 }""")
sub('   if(which==6)','   if(tag==', '')
sub("for(let b of document.querySelectorAll('[data-v]'))","let fingers=", """function pose(v,ex=false,hide=false,detail=false) {
 mode=v;detailActive=detail;cover=hide;apart=ex;cut=false;$('sbar').value=0;reset()
 if(mode=='R')setcam(model.orig)
 if(which&&hide&&mode!='R')setcam([-.5,-1,-.52])
 if(ex&&!which)setcam(model.detcam)
 if(ex&&which&&mode=='R')setcam([-.93,-.81,.35])
 if(which&&detail)setcam([.55,-1,-.65])
 refresh()
}
for(let b of document.querySelectorAll('[data-v]'))b.onclick=()=>pose(b.dataset.v)
$('cover').onclick=()=>pose(mode,apart,!cover)
$('apart').onclick=()=>pose(mode,!apart,cover,detailActive)
$('cut').onclick=()=>{cut=!cut;refresh()};$('sbar').oninput=schedule
$('same').onclick=()=>{equal=!equal;refresh()}
$('detail').onclick=()=>pose(mode,false,false,!detailActive)
$('home').onclick=()=>pose(innerWidth<650?'B':'AB')
""")
j=j.replace("if(detailActive)mode=innerWidth<650?'B':'AB'", "mode=innerWidth<650?'B':'AB'")
j=j[:j.index('window.capturePose=')]+"""window.snap=(...args)=>{document.body.classList.add('photo');resize();pose(...args)}
choose(0)"""
pre=[]
for n in ['09','10']:
 p=P('work/'+n+'AB.jpg')
 pre.append('data:image/jpeg;base64,'+base64.b64encode(p.read_bytes()).decode() if p.exists() else '')
for a,b in [('LICENSE',P('../raw/three.LICENSE').read_text()),('THREE',P('../raw/three.js').read_text()),('CONFIG',json.dumps(cfg,ensure_ascii=False)),('CODE',j),('SCENES','['+','.join(P('work/'+n+'.scene').read_text() for n in ['09','10'])+']'),('FALLBACK',json.dumps(pre))]:s=s.replace('@@'+a+'@@',b)
P('review/CAE-09-10.html').write_text(s)

