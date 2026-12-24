from pathlib import Path as P
import zipfile,hashlib,json,csv,os,sys
os.chdir(P(__file__).resolve().parents[1])
meta=json.loads(P('src/cases.json').read_text())
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
items=['README.txt','checks.csv','rebuild.py']
repro=P('work/CAE-8-1v8_97_w/step')
ref={i['file']:i['sha256'] for i in json.load(open('../raw/sources.json'))}
ref['sys_multigpu_wl_stress.cfg']=json.load(open('../candidates_06_07/raw/manifest.json'))['configs/sys_multigpu_wl_stress.cfg']['sha256']
nsol=0
with open('step/checks.csv','w',encoding='utf-8-sig') as f:
 w=csv.writer(f)
 w.writerow(['case','name','n_solids','closed_solidcraft','sum_OCP_mm3','sum_SolidCraft_mm3','relative_volume_error','max_single_body_relative_roundtrip_error_ocp','CAD_pairs_narrow_pass','CAD_overlaps','screened_reference_candidates','screened_reference_crossings','step_sha256','reference_file','reference_sha256','source_url'])
 for d,k in zip(meta,['yaris.zip']*3+['free.zip','yaris.zip','gear.zip','sys_multigpu_wl_stress.cfg','fw.step']):
  i=d['no'];step=P('step/'+i+'.step');path=step.with_suffix('.csv')
  assert path.read_bytes()==(repro/path.name).read_bytes()
  items.extend([step.name,path.name])
  a=list(csv.DictReader(path.open(encoding='utf-8-sig')))
  j=json.load(open('work/'+i+'.step.json'));c=json.load(open('work/'+i+'.check.json'))
  fit=json.load(open('work/'+i+'.fit.json')) if i!='07' else None
  assert c['solids']==len(a)==d['count']==j['body_count']==len(j['bodies'])
  assert not c['overlap'] and (not fit or not fit['crossings'])
  assert all(k['closed'] for k in j['bodies']) and not P('work/'+i+'.step.err').stat().st_size
  nsol+=len(a);v=sum(float(s['volume_mm3']) for s in a);b=j['total']['volume_mm3']
  assert abs(v-b)/v<1.e-8
  refpath=P('../raw/'+k) if i!='07' else P('../candidates_06_07/raw/'+k)
  assert sha(refpath)==ref[k]
  w.writerow([i,d['name'],len(a),sum(k['closed'] for k in j['bodies']),v,b,abs(v-b)/v,c['max_rel_vol'],c['new_pairs_tested'],len(c['overlap']),fit['candidate_pairs'] if fit else 'N/A',len(fit['crossings']) if fit else 'N/A',sha(step),k,ref[k],d['url']])
print(nsol,'solids')
readme="""CAE-AI Benchmark  /  Phase 02  /  설계 검토본 1  /  2026-12-20
단위는 mm와 mm³입니다. 해석과 학습을 실행하지 않았습니다. 성능과 제작성은 미검증입니다.

구성
01~08 STEP은 검토용 다중 솔리드입니다. 원본 전체 조립체는 별도 3D 화면에서 참조합니다.
01~06, 08은 신규 부품만 들어 있습니다. 04는 트레이와 지지부입니다. 07은 기준 구조도 들어 있습니다.
CSV의 B는 신규 부품, C는 기준안과 변경안에 공통으로 쓰는 부분입니다. 번호는 작성 순서입니다.
일부 CAD 프로그램은 파일을 읽을 때 순서를 바꿉니다. 그때는 체적과 경계 좌표를 대조하세요.
각 솔리드가 독립된 구매 부품은 아닙니다. 리브, 보스, 적층 접합부 등도 개별 솔리드로 만들었습니다.
04와 08은 원본 (x, y, z)를 (x, -z, y)로 옮겼습니다. 04는 모듈 중심을 X 방향으로 각각 ±109 mm 옮겼습니다.
07은 STAMP2.5D MultiGPU의 다이 평면 배치를 사용했습니다. 다이 스택, 높이, 접속 배열과 방열 구조는 자체 제안입니다.

검사 내역
Open CASCADE로 생성하고 STEP을 다시 읽어 솔리드 수, 유효성, 개별 체적을 확인했습니다.
SolidCraft 0.68.0의 eval로 8개를 다시 읽어 닫힘 여부와 합산 체적을 대조했습니다. 재료나 질량은 판정하지 않았습니다.
checks.csv에 두 결과와 원본·STEP의 SHA-256을 남겼습니다. 원본 열의 파일명은 서버 로컬명입니다.
STEP 내부 부품쌍은 경계 상자에서 걸러낸 뒤 교집합 체적을 확인했습니다. 기준은 축별 0.00001 mm와 체적 0.00001 mm³입니다.
07 이외 예제는 원본에서 선택해 표시한 표면과 변경안 표면의 비공면 교차도 선별했습니다. 허용값 0.025 mm를 적용했습니다.
이 검사는 설계 승인이나 안전성 확인을 대신할 수 없습니다. 면 접촉, 미세 간극, 완전 포함, 움직이는 부품의 궤적은 따로 확인해야 합니다.
원본 FE 표면의 판 두께, 체결, 용접, 접촉 및 재료는 반영하지 않았습니다. 04의 동일 질량 비교에는 같은 모듈 2개를 쓴 별도 기준안이 필요합니다.

재작성
원본 없이 신규 솔리드만 재생성할 수 있게 rebuild.py를 동봉했습니다. 외부로 데이터를 전송하지 않습니다.
시험 환경은 Linux arm64, Python 3.12.3, numpy 2.5.5, cadquery-ocp-novtk 8.0.1.1.0입니다.
같은 의존성을 갖춘 환경에서 python rebuild.py 또는 python rebuild.py 3 6 등으로 실행합니다.
현재 경로 아래 새 폴더에 기록합니다. 원본 표면 교차 검사는 서버의 원본 파일이 필요하여 별도입니다.
작성 코드를 별도 폴더에서 다시 실행해 8건의 솔리드명, 순서, 경계 좌표, 체적 CSV가 일치함을 확인했습니다.

출처 및 사용 범위
비공개 검토용입니다. 원본별 사용 조건을 확인하기 전 외부 재배포를 삼가세요.
01·02·03·05는 George Mason University CCSA의 2010 Toyota Yaris v2j 부분 형상 기준입니다.
04는 FreeTwinEV D3.1, 08은 Framework Computer의 Framework Laptop 13 CAD를 기준으로 변경했습니다.
두 기준 자료의 표기는 CC BY 4.0입니다. https://creativecommons.org/licenses/by/4.0/
06은 Altair SimLab OS-SL-T 1030의 GDA 표면에서 접합부 윤곽과 체결점 중심을 추출했습니다.
07은 MicroSystemsDesignLab의 STAMP2.5D 입력 파일 sys_multigpu_wl_stress.cfg를 참조했습니다.
"""
for d in meta:readme+='\n'+d['no']+'  '+d['src']+'\n'+d['url']+'\n'+d['body']+'\n'+d['note']+'\n'
P('step/README.txt').write_text(readme,encoding='utf-8-sig')
zpath='review/CAE-8-STEP.zip'
with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,compresslevel=8) as z:
 for i in items:z.write('step/'+i,'CAE-8/'+i)
with zipfile.ZipFile(zpath) as z: assert z.testzip()==None

