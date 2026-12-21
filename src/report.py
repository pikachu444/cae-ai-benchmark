from status import *
import numpy as np
def f(x,n=3):
 try:return f'{float(x):.{n}f}'
 except ValueError:return '미계측'
def build():
 lines=['# Phase01 개선 보고서 v2 · 중간 검증본','기존 신경망과 새 실험을 구분했다. 아래 수치는 프로젝트 계산값이다. 논문 결과와 상용 HiDeNN-AI의 실측 결과는 포함하지 않는다. 자체 C-HiDeNN은 물리 계산으로, 학습한 신경망과 비용 구조가 다르다.','## 동적 충돌 · 기존 독립 시험 118건 재집계','OpenCourant의 한 설계 전체를 한 케이스로 본다. 아래 표는 원래 분할과 기존 모델 그대로다. 단위는 mm이며 각 변형체 노드·저장 시점·세 성분의 제곱오차를 합쳐 RMSE를 구했다. 공구와 강체 지지대는 모두 제외했다. 기존 전체 노드 RMSE도 60개 조합 모두 재구성해 0.000001 mm 이내로 대조했다. 구버전 AR은 0.5 ms 전개라 다른 모델과 이 표로 순위를 매기지 않는다.','','|문제|시험 수|MeshGraphNet-AR|Transolver|GeoTransolver|FIGConvUNet|Crashtral S|Crashtral M|','|---|---:|---:|---:|---:|---:|---:|---:|']
 names=['각관 축압궤','원관 경사 충돌','해트 빔 3점 굽힘','구 충돌 평판','테이퍼·홈 관','용접 레일','범퍼 크래시박스','도어 측면 충돌','배터리 하부 충격','전방 구조']
 tab=rows(out/'replay/legacy60.csv');models='meshgraphnet_ar transolver geotransolver figconvunet crashtral_s crashtral_m'.split()
 for i,n in enumerate(names,1):
  e='E%02d'%i;q={a['model']:a for a in tab if a['example']==e}
  lines.append('|'+e+' '+n+'|'+q[models[0]]['cases']+'|'+'|'.join(f(q[m]['body_pooled_mm'])for m in models)+'|')
 lines+=['','이전 모델의 변형체 케이스별 오차는 부품 합계만으로 복원되지 않는다. 새 실험에서 케이스별 예측을 별도 저장한다. 직접 시간 질의 모델은 한 스텝 예측에 해당하지 않는다. 최대 변위는 저장 프레임 기준이며 솔버의 매 사이클 피크와 구분한다. 침입량은 위치와 상대 기준을 고정한 경우에만 사용한다. 부호 있는 z방향 극값만으로 침입량을 대신하지 않는다. 같은 정의의 힘·일 또는 내부에너지 출력이 양쪽에 없으면 흡수 에너지 오차를 산출하지 않는다.','',
 (out/'status05.md').read_text(),'','### 학습 개선과 원인 진단','- 학습 8건의 중간과 끝 프레임을 골라 동일 초기 가중치에서 회전 출력만 변경했다. E04의 x·y 변위 표준편차는 0.0325·0.0282 mm다. 작은 회전이 긴 지레팔을 거치며 생긴 횡변위가 이 작은 척도로 나뉘면서 초기 손실이 커졌다. 아래 값은 정규화 합성 손실이다. 변위 오차 자체와 단위가 다르다.','','|예제|모델|기존 초기화|회전 1%|회전 0|','|---|---|---:|---:|---:|']
 ctrl=rows(out/'diagnose/controls.csv')
 for e,m in sorted({(r['example'],r['model'])for r in ctrl}):
  lines+=['|'+e+'|'+m+'|'+'|'.join(f(a['weighted'])for a in ctrl if (a['example'],a['model'])==(e,m))+'|']
 lines+=['','E08의 기존 S와 M은 각각 84, 126 step에서 종료됐다. 회전 배율의 초기 효과만으로 최종 부진 전체를 설명할 수 없다. 배치·학습률·손실 가중치·예산을 함께 바꾼 재학습 결과를 단일 원인의 효과로 해석하지 않는다.','',
 '### 새 분할의 독립 시험 결과','학습 948건, 검증 119건, 시험 124건. 별도의 OOD 74건과 접촉 연구 50건은 미포함. 학습률 0.00005·0.0002·0.0006을 각 400 step으로 탐색하고 검증 케이스의 변형체 RMSE로 고른다. 각 검증 이력에서 최대 5개 시점, 시험에서는 초기 프레임을 제외한 모든 시점을 쓴다. 시드 41·73·103 전체의 시험 예측을 회수해 원본 FE에 대조한 뒤 표에 넣는다. 평균의 95% 구간과 두 모델 차이의 95% 구간은 다르다.','']
 proofs=list((out/'dyn01').rglob('verified.json'))
 if not proofs:lines+=['3시드 시험 결과가 모두 검산된 조합은 아직 없다. 검증 손실로 시험 순위를 매기지 않는다.']
 for p in proofs:
  a=rd(p);lines+=[f"- {p.parent.name} {a['n']}건, 3시드 평균 {a['case_mm']:.4f} mm, 95% 구간 {a['ci95'][0]:.4f}~{a['ci95'][1]:.4f} mm, 노드·시간 가중 {a['pooled_mm']:.4f} mm."]
  for seed in (41,73,103):
   d=p.parent/('seed'+str(seed));m=rd(d/'fit.json');test=rd(d/'test.json')
   lines+=[f"  - 시드 {seed}, {m['stop']} {m['steps']} step, 학습·검증 {m['seconds']:.1f} s, 시험 순전파 전체 {test['inference_s']:.3f} s, GPU 최대 할당 {m['peak_MiB']:.0f} MiB, {m['gpu']}"]
 lines+=['','## 정적 구조 · 기존 CalculiX C3D10 선형 기준','E8은 패키지 열변형, E9는 하우징 압력 문제다. 동적 E08·E09와 별개다. 각 40건에서 자유도 벡터의 상대 L2를 케이스 평균으로, 0부터 센 지정 절점 E8 17, E9 21064의 z방향 절대오차를 µm로 표시했다. 신경망은 기존 S01 실측이다. POD+RBF만 신경망과 동일한 180개 설계로 다시 학습했다. TD는 기존 모드 재평가다. 자체 C-HiDeNN의 시간은 설계별 풀이 시간이다.','','|문제|모델|상대 L2 %|지정점 MAE µm|학습·사전계산 s|추론 ms/건|GPU MiB|','|---|---|---:|---:|---:|---:|---:|']
 for e in ('E8','E9'):
  for a in rows(REP/'static_comparison.csv'):
   if a['example']!=e or a['method']=='POD+RBF':continue
   lines+=['|'+e+'|'+a['method']+'|'+f(float(a['relative_l2_free'])*100)+'|'+'|'.join(f(a[k])for k in ['qoi_mae_um','train_or_offline_seconds','mean_gpu_forward_ms','peak_gpu_MiB'])+'|']
  p=rd(out/f'pod180/{e}/metrics.json')
  lines+=['|'+e+'|POD+RBF 180 CPU|'+'|'.join(f(p[k])for k in ['rel_l2_pct','mae_um','fit_s','batch_ms_per_case'])+'|해당 없음|']
  c=rows(REP/f'chidenn_{e}.csv');mean=lambda k:np.mean([float(v[k])for v in c])
  lines+=[f"|{e}|자체 C-HiDeNN p=1 CPU|{100*mean('l2'):.3f}|{mean('abs_um'):.3f}|해당 없음|{1000*mean('wall_s'):.0f}|해당 없음|"]
 lines+=['','S01은 Tesla T4, POD+RBF는 Oracle ARM CPU의 40건 배치 순전파 평균이다. 데이터 준비 비용과 배치 형태가 달라 장치 간 시간 순위로 쓰지 않는다. E9의 종전 200건 POD+RBF 3.559%와 달리 180건에서는 4.144%로 TD 3.962%보다 높다. 차이의 통계적 유의성은 별개다.','',
 '### E9 기하 비선형성','동일 원본 메시와 부시 구속, 분포 압력에서 비교했다. 비선형 압력은 변형된 면의 방향을 따른다. h가 달라지면 압력 영역의 이산 면적도 달라질 수 있어 초기 합력을 함께 기록한다. 압력 영역 차이를 분리하기 전까지 순수 메시 수렴으로 판정하지 않는다.','','|설계|h mm|모드|초기 힘 N|지정점 mm|기존 선형 대비 %|','|---|---:|---|---:|---:|---:|']
 for p in sorted((out/'E9_sensitivity').glob('*/metrics.json')):
  a=rd(p);lines+=[f"|{a['i']}|{a['h']}|{'NLGEOM'if a['nl']else '선형'}|{sum(a['applied_z_N']):.3f}|{a['uz_mm']:.5f}|{100*(a['ratio_to_old']-1):+.2f}|"]
 lines+=['','설계 16에서는 선형 처짐을 8.51657 mm로 재현한 뒤 3.04373 mm를 얻었다. 큰 처짐 영역의 물리 검증에는 비선형 기준해가 필요하다. 기존 선형 데이터는 이산화한 선형 문제의 예측 비교용으로 유지한다. 선형 재료의 기하 비선형해만으로 소성 또는 실제 체결부 거동까지 확인할 수 없다.','',
 '### 자체 C-HiDeNN 차수 비교','p=1과 p=2 모두 같은 선형 시험 설계에서 상대 L2를 비교한다. 이 표는 계산이 끝난 진단 표본만 포함한다.']
 for p in sorted((out/'p_refine_stream').glob('*/paired.json')):
  a=rd(p);lines+=[f"- {p.parent.name} {a['p1']['rel_l2_pct']:.3f}% → {a['p2']['rel_l2_pct']:.3f}%. 2차 사용 절점 {a['settings']['p2']}/{a['settings']['nodes']}."]
 lines+=['','## 실행 이력과 한계','- 신경망은 632aeea7 기반으로 별도 구현했고 E04·E08 학습 묶음은 '+rd(V/'run/dyn01/plan.json')['commit']+' 이다. 분할 SHA-256은 '+sha(V/'conf/index.csv')+' 이다.','- 새 동적 시험 14개는 기존 시험과 분리했다. 입력과 단일 솔버의 고정 목록 SHA-256은 '+sha(V/'conf/unseen.json')+' 이다. 한 예제당 1~3건이므로 전체 순위 판단에는 부족하다.','- 원본은 기존 보고서와 함께 보존한다. 이 보고서와 같은 폴더의 CHANGES.md에서 코드·실행·분할·검산 경로를 찾을 수 있다. 신규 실험은 STATUS.md의 학습·회수·독립 검산 단계를 구분해 읽는다.']
 return '\n'.join(lines)
if __name__=='__main__':
 record(V/'run/report',dict(reports=[sha(REP/'static_comparison.csv'),sha(out/'replay/legacy60.csv')],interval=600))
 last=''
 while True:
  try:
   txt=build()
   if txt!=last:
    m=out/'CAE_comparison_v2.md';m.write_text('갱신 '+now()+' UTC\n\n'+txt+'\n');publish(m,'Phase01/v2/'+m.name);last=txt
  except Exception:traceback.print_exc()
  time.sleep(600)
