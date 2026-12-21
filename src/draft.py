from context import *
from collections import Counter
import re
B=P(os.environ['B']);templates=V/'run/leader/templates';dest=V/'out/draft_audit'
md=templates/'REPORT_v2_template.md';html=templates/'CAE_report_v2_template.html'
marker='<script id="report-data" type="application/json">'
data=json.loads(html.read_text().rsplit(marker,1)[1].split('</script>')[0])
examples={x['id']:x for x in data['s1']['examples']}
def field(lo,hi):
 def fmt(x):return f'{x:.5g}'.replace('-', '−')
 return fmt(lo)+'–'+fmt(hi)
def span(a):return field(min(a),max(a))
names=dict(thickness='판 두께',velocity='충돌 속도',friction='마찰계수',mass='질량',span='지점 간 거리',angle='충돌 각도',diameter='구 지름',offset='충돌 편심',groove_depth='홈 깊이',groove_position='홈 위치',taper_ratio='테이퍼 비',thickness_front='전면 판 두께',thickness_rear='후면 판 두께',weld_pitch='점용접 간격',back_thickness='후판 두께',box_thickness='크래시박스 두께',bumper_thickness='범퍼 두께',panel_gap='패널 간격',pole_x='기둥 x 위치',beam_thickness='보강빔 두께',case_thickness='케이스 두께',module_gap='모듈 간격',impact_x='충돌체 x 위치',rail_thickness='레일 두께',dash_thickness='대시 패널 두께',cross_thickness='크로스멤버 두께',floor_t='바닥 두께',rib_h='리브 높이',cam_w='카메라 개구 폭',E='탄성계수',p_centre='중앙 압력',p_side='측면 압력',die_half_width='다이 반폭',mold_cap='몰드 덮개 두께',E_sub='기판 탄성계수',alpha_sub='기판 열팽창계수',E_mold='몰드 탄성계수',alpha_mold='몰드 열팽창계수')
units=dict(angle='°',mass=' kg',velocity=' m/s',friction='',taper_ratio='',E=' MPa',E_sub=' MPa',E_mold=' MPa',alpha_sub=' K⁻¹',alpha_mold=' K⁻¹',p_centre=' MPa',p_side=' MPa')
def facts():
 x=rows(V/'conf/index.csv');r={}
 for e,a in examples.items():
  if len(e)==3:
   t=[b for b in x if b['run_id'].startswith(e+'_')and b['split']in ('train','val','test')]
   n=Counter(b['split']for b in t);par=[json.loads(b['params'])for b in t]
   ranges={k:span([p[k]for p in par])for k in par[0] if k not in ('run_id','end_time')and len({p[k] for p in par})>1}
   header='채택 설계의 실측 범위'
  else:
   m=rd(REP/(e+'.json'));n={k:len(v)for k,v in m['split'].items()}
   f=next((COMP/'work/stores').glob(e+'*/index.json'));assert sha(f)==m['index_sha256']
   ranges={p['name']:field(p['lo'],p['hi'])for p in rd(f)['params']}
   header='설계 입력 범위'
  vals=[names[k]+' '+v+units.get(k,' mm')for k,v in ranges.items()]
  r[e]=dict(name=a['name'],desc=a['desc'],qoi=a['qoi'],counts=[n[k]for k in ('train','val','test')],ranges=ranges,vars=vals,source=header)
 for e,desc,fields,fixed in [('01','Yaris 사이드 멤버 부분 모델에 격판과 절곡 웹을 추가했습니다. 65 kg 충격체로 축 방향 압궤를 계산합니다.',('첫째 격판 좌표','둘째 격판 좌표'),'DP590, 10 m/s, 두께 배수 1, 마찰계수 0.16'),('02','Yaris 범퍼 빔의 양쪽에 2단 크래시박스를 배치했습니다. 90 kg 충격체로 축 방향 하중을 가합니다.',('단 전환 좌표','전방 폭'),'DP590, 10 m/s, 두께 배수 1, 마찰계수 0.16'),('09','PINE64 좌표를 바탕으로 뒤판과 별도 거치대를 구성했습니다. 대칭 모델에서 두 부시에 각각 −1 N을 가합니다.',('패드 간격','기준 폭'),'뒤판 두께 2.1 mm, 반쪽 모델 합력 −2 N')]:
  a=[v for v in rows(B/'conf/split.csv')if v['case']==e]
  counts=Counter(v['split']for v in a)
  assert len(a)==len({v['geom_hash']for v in a})==60
  split='학습 32개, 검증 8개, 보간 8개, 구조 제외 4개, 범위 밖 8개로 고정했습니다.'
  assert [counts[k]for k in ['train','val','interp','structure','extra']]==[32,8,8,4,8]
  typ={'01':'격판 4·5장 학습, 3장 제외','02':'단실·4셀 학습, 2셀 제외','09':'이중 가로보·사선 지지대 학습, 단일 중앙 가로보 제외'}[e]
  r[e]=dict(desc=desc+' '+split,counts=dict(counts),fixed=fixed,vars=[typ]+[v+' '+span([float(b[k])for b in a if b['split']=='train'])+' mm' for v,k in zip(fields,('x','y'))],split=split)
 return r
def build():
 original=md.read_text()
 f=facts()
 s=original
 def swap(pattern,val,n=1):
  nonlocal s
  assert pattern in s,pattern
  s=s.replace(pattern,val,n)
 swap('{작성일}','2026-12-21 · 확정 사실 사본')
 swap('{데이터·코드 버전}','v2, 분할 '+sha(V/'conf/index.csv')[:12])
 swap('{데이터·코드 버전}','geometry_v2, 분할 '+sha(B/'conf/split.csv')[:12])
 swap(next(l for l in s.splitlines()if l.startswith('{핵심 결과')),'2026-12-21 학습은 감사로 보류 중입니다. 학습 조건은 개정 예정안입니다. 이 사본은 설계와 입력 범위, 고정 분할을 확인하는 용도입니다. 성능과 순위는 아직 기입하지 않았습니다. 연구1의 E05와 정적 예제에도 일부 형상 치수 변화가 있습니다. 연구2에서는 구조 자체를 학습에서 제외한 시험까지 구분합니다. 아래의 완료형 문장은 원본 틀의 고정 문구입니다.')
 swap(next(l[l.index('{E9의'):] for l in s.splitlines() if '{E9의' in l),'E9는 h=1.6 mm 메시에서 기하 비선형을 적용해 새 기준해를 계산 중입니다.')
 swap('{경로}','Phase01/v2/conf/index.csv 및 Phase02/geometry_v2/conf/split.csv')
 for k,v in [('{모델별 고정값}','연구1 동적 4'),('{대표 예제 {n}개에서 탐색 후 모델별 고정값}','모든 동적 신경망은 E04·E08에서 동일한 3개 후보로 각 1,600 step 탐색 예정'),('{optimizer step 또는 처리 표본 수}','최대 40,000 step, 수렴 우선, 감사 중 실행 보류'),('{warmup 이후 patience, 최소 step}','30 step 준비 후 200 step마다 검증, 인내 8회, 최소 1,600 step'),('{전 조합 1개 + 예제 {n}개에서 3개}','선행 E04·E08 직접 예측은 3시드 배정, Crashtral 3시드 검산. 나머지 기본 1시드, E02·E06·E10은 3시드 예정'),('{Kaggle T4 / RTX 3060 배정 기준}','Kaggle T4와 RTX 3060, conf/primary.csv 참조'),('{0.5}','0.5'),('{통일 조건}','고정 배치와 step 예산'),('{조치}','0.01배는 선행 대조용. 감사판은 물리 길이로 회전각 정규화'),('{NLGEOM 결과}','h=1.6 mm, NLGEOM 재계산 중'),('{예: C-HiDeNN·HiDeNN-TD는 자체 구현이며 상용 HiDeNN-AI와 다를 수 있다.}','C-HiDeNN과 HiDeNN-TD는 자체 구현입니다. 상용 HiDeNN-AI 실측은 없습니다.'),('{예: 연구2의 형상 변화는 {범위}에 한정된다.}','현재 연구2의 고정 분할은 01·02·09 세 예제에 한정됩니다.'),('{예: 시험 케이스 수가 예제당 {n}건으로 신뢰구간이 넓다.}','미학습 구조 시험은 예제별 네 설계입니다. 구조 전체를 한 번씩 순환하는 교차검증은 수행하지 않았습니다.')]:swap(k,v)
 swap('{n} 시드, 신뢰구간','1 또는 3 시드, 신뢰구간')
 def ns(t):return '학습 %d · 검증 %d · 시험 %d건.'%tuple(t)
 for e in ['E01','E02']:swap('학습 {n} · 검증 {n} · 시험 {n}건.',ns(f[e]['counts']))
 for k in ['thickness','velocity','mass','friction']:swap('{범위}',f['E01']['ranges'][k])
 swap('{예: 최대 압궤량 mm}','최대 압궤량 mm')
 swap('{공학 지표}','최대 압궤량')
 swap('{설명 2~3문장}',f['E02']['desc'])
 swap('{인자와 범위}',', '.join(f['E02']['vars']))
 swap('{지표}',f['E02']['qoi'])
 first=s[s.index('| 알고리즘 | 상대 L2'):s.index('\n\n그림: 대표 시험')]
 def grid(e):
  tab=first.replace('최대 압궤량',f[e]['qoi'])
  if e in ('E8','E9'):
   tab=tab.replace('MeshGraphNet-AR','MeshGraphNet')
   tab+='\n'+'\n'.join('| '+a+' | {값 [CI]} | {값 [CI]} | {값} | 해당 없음 | {값} |'for a in ('HiDeNN-TD','POD+RBF'))
   tab='\n'.join(l.replace('| {값} | {값} | {값} |','| {값} | 해당 없음 | {값} |')for l in tab.splitlines())
  return tab
 blocks=[grid('E02')]
 for e in list(examples)[2:]:
  x=f[e];desc=x['desc']+' '+ns(x['counts'])
  if e=='E9':desc+=' 이 수는 비선형 재계산 대상입니다.'
  blocks.append(f"#### {e} {x['name']}\n\n{desc}\n\n{x['source']}는 "+', '.join(x['vars'])+'입니다.\n\n'+grid(e))
 swap('{E01과 같은 표}','\n\n'.join(blocks))
 swap('{부품 구성과 하중 조건 2~3문장.}',f['01']['desc'])
 swap('해석 {n}건, 서로 다른 형상 {n}개.','해석 대상 60건, 서로 다른 형상 60개.')
 swap('{예: 격판 간격 {범위} mm, 웹 단면 높이 {범위} mm}',', '.join(f['01']['vars']))
 swap('{예: 충돌 속도, 재료, 판 두께}',f['01']['fixed'])
 tab=s[s.index('| 알고리즘 | 보간 형상'):s.index('\n\n그림: 미학습 형상')]
 for e in ['02','09']:
  x=f[e]
  swap('{같은 형식}',x['desc']+' 서로 다른 형상 60개를 배정했습니다.\n\n학습 구조와 치수는 '+', '.join(x['vars'])+'입니다. 고정 조건은 '+x['fixed']+'입니다.\n\n'+tab)
 swap('{해시}','연구1 '+commit()+' · 연구2 '+commit(B))
 swap('{해시}',sha(V/'conf/index.csv')+' · '+sha(B/'conf/split.csv'))
 swap('{경로}','~/projects/CAE-AI-Benchmark/Phase01/v2/out 및 Phase02/geometry_v2/out')
 swap('{명령}','자료 추출 스크립트 Phase01/v2/src/draft.py')
 # No numeric results, rankings or preview placeholders from v1.
 s=s.replace('{값} ({순위})','미측정').replace('{값 [CI]}','미측정').replace('{값 (×)}','미측정').replace('{값}','미측정')
 prefix,txt=s.split('-->',1)
 txt=txt.replace('모드 {n}개','모드 {n}개').replace('{추가 예제}','추가 배정 없음').replace('{모델 1}','모델 1').replace('{모델 2}','모델 2').replace('{모델 3}','모델 3')
 txt=txt.replace('{기준}','미확정').replace('{변화}','집계 전').replace('{순위·오차 변화}','집계 전').replace('{수렴/미수렴/실패}','판정 전')
 txt=re.sub(r'\{(결과 해석|3~5개 문장)[^}]*\}','결과 검산 후 작성합니다.',txt)
 txt=re.sub(r'\{[^{}]+\}','미측정',txt)
 s=prefix+'-->'+txt
 for h in original.splitlines():
  if h.startswith('#')or h.startswith('|---'):assert h in s
 assert len(f)==15
 return s,f
if __name__=='__main__':
 s,f=build()
 record(dest,dict(markdown=sha(md),html=sha(html),phase1=sha(V/'conf/index.csv'),phase2=sha(B/'conf/split.csv'),commit2=commit(B),scope='facts'))
 dump(dest/'facts.json',f);(dest/'REPORT_v2_draft.md').write_text(s)
 print(now(),len(f),len(s))
