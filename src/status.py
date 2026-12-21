from context import *
import traceback
out=V/'out'
B=V.parents[1]/'Phase02/geometry_v2'
remote='gdrive:crashtral-study/CAE-AI-Benchmark/'
def report():
 h=out/'E9_sensitivity'
 used=sorted(h.glob('*/metrics.json'))
 n=len(list((out/'recovery').glob('E*.json')))
 a=out/'ar2ms/summary.csv'
 text=['# CAE 예측 모델 비교 진행 상황','## Phase01 개선판 v2',f'- 누락 데이터 복구 및 전송 검산 {n}/20건. 분할과 QC는 별도 판정.','- POD+RBF 각 180건 학습 후 40건씩 예측 재검산 완료. 기존 선형 해석 대비 케이스 평균 상대 L2는 E8 2.529%, E9 4.144%.','- MeshGraphNet-AR 기존 가중치 재평가. 아래 수치는 2 ms 정수 간격만 포함한 변형체 케이스 평균 RMSE. 마지막 짧은 간격을 포함한 값은 별도 보관.']
 if a.exists():
  for r in rows(a):
   if r['scope']=='body'and r['grid']=='strict_2ms':
    text.append(f"  - {r['example']} {r['mode']} {r['count']}건, {float(r['case_mean_mm']):.3f} mm")
 text+=['','### 정적 E9 기준해 점검',f'완료한 조건 {len(used)}/16개. 원본과 같은 지정 위치 z 변위로 비교. 비선형은 변형면을 따르는 압력 조건.','', '|설계|메시 크기 mm|해석|지정점 mm|','|---|---:|---|---:|']
 for f in used:
  r=rd(f);text.append(f"|{r['i']}|{r['h']}|{'NLGEOM' if r['nl'] else '선형'}|{r['uz_mm']:.5f}|")
 for folder in [V,B]:
  if folder==B:text+=['','## Phase02 형상 일반화']
  for file in sorted((folder/'out').glob('status*.md')):
   text+=['',file.read_text()]
 text+=['','### 실행 확인','Oracle에서 확인한 전용 tmux 작업']
 sessions=subprocess.check_output(['tmux','ls','-F','#S'],text=True).splitlines()
 text += ['- '+x for x in sessions if x.startswith('cae-v2-')and 'status' not in x] or ['- 실행 중인 전용 세션 없음']
 text+=['','기존 R18 감시기의 상태 파일은 별도로 유지합니다. 완료 집계에는 결과 파일이 있는 조건만 포함합니다. 기존 시험 재평가와 새 미공개 시험은 구분합니다.']
 return '\n'.join(text)
def publish(src,name):
 subprocess.run(['rclone','copyto',str(src),remote+name,'--retries','2','--low-level-retries','3'],timeout=110,check=True)
 b=subprocess.check_output(['rclone','cat',remote+name],timeout=50)
 assert b==src.read_bytes()
 print(now(),name,sha(src),flush=True)
if __name__=='__main__':
 record(V/'run/status',dict(every_s=120,drive=remote))
 prev=None;last=0
 while True:
  try:
   msg=report()
   if msg!=prev or time.time()-last>=900:
    p=out/'STATUS.md';stamp=dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).strftime('%F %H:%M KST')
    p.write_text('갱신 '+stamp+'\n\n'+msg+'\n')
    publish(p,'STATUS.md');prev=msg;last=time.time()
  except Exception:traceback.print_exc()
  time.sleep(120)
