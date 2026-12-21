from context import *
import zipfile,itertools,io
R=P(__file__).resolve().parents[1]
r=R/'run/dispatch01'
split=R/'conf/split.csv';proof=R/'out/verified.csv'
task='P2_GEO01'
allcases=rows(proof)
assert len(allcases)==len({x['key']for x in allcases})==180
assert sha(split)=='e32db8b808596dd8db08dfbc5789b9b8c6022767fa5942cb934fe69c88f34526'
for e in ('01','02','09'):
 a=[t for t in allcases if t['case']==e]
 assert len(a)==60 and {t['layout']for t in a if t['split']=='structure'}=={'C'}
 assert all(t['layout']!='C'for t in a if t['split']!='structure')
 assert [sum(t['split']==s for t in a)for s in ('train','val','interp','extra','structure')]==[32,8,8,8,4]
assert all(all(i[k]==next(t for t in allcases if i['key']==t['key'])[k] for k in ('case','group','split','geom_hash','layout'))for i in rows(split))
worker=R/'src/pc_geometry.py';compile(worker.read_text(),str(worker),'exec')
r.mkdir(exist_ok=False,parents=True)
packet=r/(task+'.zip')
jobs=[]
cfg=dict(commit=commit(R),worker=sha(worker),split=sha(split),proof=sha(proof),qc='d0a4d8dcb8cb6947ea1f64e81a1132b2efbdda22df78e24c56a687f48a3a7aec',programs=dict(starter='606b8d9785bb79305ede5e1467fff6e07331678ae619fe9d4e118df6c5c1309e',engine='7530cba04c5e73fa93167496d5e11476318084c84fff9c6b0dfccc35267a81a9',th_to_csv='ad5b8a76b5a13aa695616f15af400ad1ea344a1afb37a2480f17aaa0ec758d01'),jobs=jobs)
with zipfile.ZipFile(packet,'x',compression=8)as z:
 z.write(worker,worker.name)
 for j in range(16):
  for layout in range(2):
   for e in ('01','02'):
    a=[t for t in allcases if t['group']==e+'train'+str(j)][layout]
    k=a['key'];f=R/a['file'];g=f.with_suffix('.json')
    assert a['split']=='train'and sha(f)==a['artifact_sha']and f.name==k+'.k'
    assert rd(g)['params']['end_time']==60.05
    h=f"/H3D/DT\n0 0.05\n/H3D/NODA/DIS\n/H3D/NODA/DIS/TMAX\n/H3D/NODA/CONT/TMAX\n/RUN/{k}/1/\n60.05\n/TFILE/4\n0\n/STOP\n0 0 0 1 1\n/PARITH/OFF\n/TH/TITLE\n"
    z.write(f,f.name);z.write(g,g.name);z.writestr(k+'.rad',h)
    jobs.append(dict(key=k,layout=a['layout'],split='train',k=sha(f),json=sha(g),rad=hashlib.sha256(h.encode()).hexdigest()))
 dump(r/'manifest.json',cfg);z.write(r/'manifest.json','manifest.json')
assert len(set(q['key']for q in jobs))==len(jobs)==64
with zipfile.ZipFile(packet)as z:assert z.testzip()==None and len(z.namelist())==194
msg=f"""# 노트북 인계 · {task}

2026-12-21 KST. 단일 작업 번호 {task}. 담당은 기존 Windows 노트북입니다. 새 세션과 수동 중복 실행은 금지합니다.

- 이번 배정은 연구2 01 사이드 멤버와 02 범퍼의 학습용 형상 각 32건입니다. 두 예제를 교대로 해석합니다. 검증과 미공개 시험 56개는 이 묶음에서 제외했습니다. 연구1 E04 GPU 작업은 유지합니다. 연구1의 추가 14건과 과거 60회 대기열은 실행하지 않습니다.
- Google Drive의 같은 폴더에 둔 {packet.name} 안의 manifest.json이 작업 목록입니다. 노트북에서 동기화한 묶음의 해시와 solver를 확인한 뒤 기존 연결로 한 번만 접수합니다. PC에서 따로 실행할 필요가 없습니다.
- 결과 위치는 C:/SourceCodes/CAE-AI-Benchmark/Phase02/geometry_v2/{task}입니다. consumer.json은 수신, live.json은 진행, runs/설계번호/run.json은 해석 시작, receipt.json은 회수 전 현장 검산입니다. Oracle은 연결을 통해 읽고 별도 검산합니다. 동일 폴더가 있다면 새 작업을 만들지 않습니다.
- OpenCourant 2스레드, 10 m/s, 두께 배수 1, 초기 구간 60.05 ms, H3D 0.05 ms, 변위·접촉 TMAX와 매 사이클 이력을 저장합니다. 충격체 질량×가속도를 접촉 충격량 차분 및 운동량 차분과 대조합니다. 반발·분리 1 ms 미충족 시 연장 검토로 보류합니다. 미완료를 완료로 세지 않습니다.
- 전 이력 에너지 오차 5%, 시간 증분 감소 10배, 전역 HG와 부품 HE 비율 각 10% 미만 조건입니다. 질량 추가, 음체적, 종료 실패, 불완전 이력, 주요 피크 불일치도 보류합니다. 메모리 1.55 GiB와 디스크 24 GiB가 확보될 때까지 대기합니다.
- 입력 ZIP SHA-256은 {sha(packet)}입니다. 분할 SHA-256은 {sha(split)}이며 코드 커밋은 {commit(R)}입니다.
"""
(r/'HANDOFF_laptop_P2_GEO01.md').write_text(msg)
dump(r/'run.json',dict(commit=commit(R),config_sha256=sha(r/'manifest.json'),packet=sha(packet),request=sha(r/'HANDOFF_laptop_P2_GEO01.md'),at=now()))
print(jobs[0]['key'],jobs[1]['key'],packet.stat().st_size,sha(packet))

