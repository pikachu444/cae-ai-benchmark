# 노트북 측 인계 문서 (2026-12-16 23:20 KST 작성)

Claude 사용 한도 때문에 2026-12-21(월) 08:00 KST까지 Claude를 쓸 수 없습니다. 그동안 노트북 쪽 감시와 후속 작업은
**Codex Astra6.3 (`gpt-6.3-astra`)** 가 맡습니다. Codex를 호출할 때는 항상 `-m gpt-6.3-astra`를 지정합니다.
대부분의 작업은 결정론적 감시 스크립트(`experiments\laptop\watcher.py`)가 자동으로 진행합니다.
Codex는 실패를 진단하거나, 사용자가 이 문서를 근거로 지시할 때만 개입합니다.

## 1. 분산 환경

| 위치 | 역할 | 비고 |
|---|---|---|
| 노트북 (이 PC, RTX 3060 Laptop 6 GB, RAM 16 GB) | FE 해석 배치(`sims\batch.py`, OpenCourant만 사용), 예제별 Drive 게시(`sims\publish_watch.ps1`), 해석 종료 후 무거운 모델 학습 | 이 문서의 대상 |
| Google Drive `G:\내 드라이브\crashtral-study\` | Oracle 서버의 `gdrive:`와 같은 저장소 | `data_v1\`: 예제별 tar, `index.csv`, `manifest.json`, `DONE_Exx`, 최종 `DONE` |
| Oracle 서버 | Kaggle 학습을 실행하고 감시 | 서버 쪽 인계 문서가 따로 있습니다(Oracle 측 HANDOFF.md, 짝 문서). |
| Kaggle | 학습 1차 라운드 `crashtral-spec-r1`: crashtral_s, crashtral_m, transolver, geotransolver, figconvunet × E01, E05, E06, E07, E02 | 최대 11.3 h로 늦어도 12/17 10:00 KST쯤 종료. 끝나면 `runs_r1\<예제>\<모델>\`에 요약과 미수렴 런의 `last.pt`를 올리고 `runs_r1\DONE`을 씁니다. |

- 노트북 Drive 경로와 서버의 `gdrive:`는 같은 데이터이고, 동기화에 몇 분 정도 지연이 있을 수 있습니다.
- 공개 저장소: `C:\SourceCodes\crashbench-public` (GitHub `pikachu444/crashbench`).
  - `67417d8`는 푸시된 상태입니다.
  - **`632aeea`는 로컬에만 있습니다.** 사용자가 명시적으로 허락하기 전에는 절대 푸시하지 않습니다.
  - 노트북 학습은 이 작업 트리(632aeea)를 `PYTHONPATH=src`로 사용합니다. 다른 브랜치로 바꾸거나 체크아웃하지 마십시오.
- 연구 저장소 `C:\SourceCodes\crashtral-study`는 로컬 전용입니다. 커밋만 하고 원격으로 푸시하지 않습니다.

## 2. 현재 상태 (23:00 KST 기준)

| 예제 | 계획 | 완료 | 실패 | 남음 | Drive |
|---|---|---|---|---|---|
| E01 | 128 | 127 | 1 | 0 | DONE_E01 |
| E02 | 83 | 72 | 11 | 0 | DONE_E02 |
| E03 | 158 | 151 | 7 | 0 | DONE_E03 |
| E04 | 158 | 약 80 | 0 | 약 78 | 진행 중 |
| E05 | 138 | 138 | 0 | 0 | DONE_E05 |
| E06 | 138 | 138 | 0 | 0 | DONE_E06 |
| E07 | 138 | 138 | 0 | 0 | DONE_E07 |
| E08 | 158 | 56 | 0 | 102 | 대기 |
| E09 | 168 | 55 | 1 | 112 | 대기 |
| E10 | 88 | 57 | 0 | 31 | 대기 |

- 해석 전체 완료 예상: 12/17 05:00–07:00 KST (E10이 런당 약 11분).
- 2런×4스레드가 1런×8스레드보다 1.5–2.4배 빠릅니다. 배치는 RAM이 부족할 때만 자동으로 1×8로 바꿉니다.
- 실행 중인 프로세스:
  - 배치: PID는 `logs\batch_pid.txt`, 출력은 `logs\batch_full5.out.log`
  - 게시 감시: `publish_watch.ps1`
  - 학습 감시: PID는 `logs\handoff_watch.pid`

## 3. 노트북 학습 계획 (사용자 결정 12/16 23:08 KST, `experiments\laptop\PLAN.md`)

1. FE 배치가 완전히 끝난 뒤에만 시작합니다(`data_v1\DONE`가 있고 배치 프로세스가 종료된 상태). 시작할 때마다 VRAM 4.5 GB 이상, RAM 3 GB 이상이 비어 있어야 합니다.
2. 처리량 측정(bench): meshgraphnet_ar, crashtral_m, geotransolver, figconvunet. 예제는 E01, 배치 크기는 자동.
3. mgn_ar 학습: E01, E05, E06, E07, E02, E03. Kaggle 1차 라운드에는 없는 모델입니다.
4. crashtral_m, geotransolver, figconvunet 학습: E03, E04, E08, E09, E10. Kaggle 1차 라운드가 다루지 않는 예제입니다.
5. mgn_ar 학습: E04, E08, E09, E10.
6. `runs_r1\DONE`이 생기면 그 시점에 다음 작업을 큐 맨 앞에 넣습니다.
   - 1차 라운드에서 수렴한 예제×모델(`run.json`의 `converged: true`)은 건너뜁니다.
   - 미수렴 쌍은 `last.pt`를 `experiments\laptop\runs\<모델>_specialist_<예제>\`로 복사한 뒤 이어서 학습합니다. sweep이 `last.pt`를 자동으로 재개합니다(`resume="auto"`).
- 설정: `experiments\laptop\laptop_specialist.yaml`
  - Kaggle과 같은 수렴 규칙: patience 8, 최소 개선 1%, 최대 300 epoch, 시간 상한 6 h(MGN 계열은 3 h)
  - 노트북 전용: VRAM 목표 4.5 GB, RAM 캐시 끔, 데이터 로더 worker 0
- 결과: `experiments\laptop\runs\<런 이름>\`(`run.json`, `metrics.jsonl`, `best.pt`, `model.pt`)와 `sweep_status.csv`
- 단계별 로그는 `logs\laptop_train\<단계>.log`, 완료 표시는 `experiments\laptop\state\<단계>.done`입니다.

## 4. 명령어 (PowerShell, `C:\SourceCodes\crashtral-study`에서 실행)

```powershell
$env:PYTHONUTF8 = '1'
# 상태 확인
Get-Content logs\handoff_watch.log -Tail 30
.venv\Scripts\python.exe -B experiments\laptop\watcher.py --once
Get-ChildItem experiments\laptop\state
Get-Content logs\batch_full5.out.log -Tail 5
# 감시 스크립트 시작/재시작 (이미 실행 중이면 아무것도 하지 않음)
powershell -ExecutionPolicy Bypass -File experiments\laptop\start_watcher.ps1
# 감시 스크립트 정지 (이 감시 프로세스만 종료)
Stop-Process -Id (Get-Content logs\handoff_watch.pid)
# 단계를 직접 실행할 때 (감시 스크립트를 정지한 뒤)
$env:PYTHONPATH = 'C:\SourceCodes\crashbench-public\src'
Set-Location C:\SourceCodes\crashbench-public
C:\SourceCodes\crashtral-study\.venv\Scripts\python.exe -B -m crashbench sweep specialist --config C:\SourceCodes\crashtral-study\experiments\laptop\laptop_specialist.yaml --models meshgraphnet_ar --examples E01 --jobs-per-gpu 1 --device cuda:0 --data-root C:\SourceCodes\crashtral-study\data --output-dir C:\SourceCodes\crashtral-study\experiments\laptop\runs
C:\SourceCodes\crashtral-study\.venv\Scripts\python.exe -B -m crashbench bench --models crashtral_m --example E01 --config C:\SourceCodes\crashtral-study\experiments\laptop\laptop_specialist.yaml --steps 200 --device cuda:0 --data-root C:\SourceCodes\crashtral-study\data --batch-size auto --vram-target-gb 4.5 --cache none --num-workers 0
```

FE 배치 재개 명령입니다. 배치 프로세스가 비정상 종료했을 때만 실행합니다. 검증을 마친 런은 건너뛰므로 다시 실행해도 안전합니다.

```powershell
$env:PYTHONUTF8 = '1'
$p = Start-Process .venv\Scripts\python.exe -ArgumentList '-B','sims\batch.py','--jobs','2' -WindowStyle Hidden -PassThru -RedirectStandardOutput logs\batch_full6.out.log -RedirectStandardError logs\batch_full6.err.log
$p.Id | Set-Content logs\batch_pid.txt
# 게시 감시가 꺼져 있으면 다시 시작
Start-Process powershell -ArgumentList '-ExecutionPolicy','Bypass','-File','sims\publish_watch.ps1' -WindowStyle Hidden
```

## 5. 장애 대응

| 상황 | 대응 |
|---|---|
| 배치 일시정지 (`batch.log`에 `paused 60 s ... RAM`) | 정상 동작입니다. RAM이 확보되면 자동으로 다시 진행합니다. 다른 프로세스는 종료하지 않습니다. |
| 배치 프로세스 종료, `DONE` 없음 | §4의 재개 명령을 실행합니다. 원인은 `logs\batch_full*.err.log`에서 확인합니다. |
| QC 실패 (`sims\<예제>\failed.csv`) | 실패는 기록된 뒤 건너뛰며, 데이터에는 들어가지 않습니다. 재시도하지 않습니다. 실패가 많으면 사용자에게 보고만 합니다. |
| CUDA OOM (단계 로그의 `out of memory`) | 감시 스크립트가 2분 뒤 한 번 다시 시도합니다. 그래도 실패하면 `state\<단계>.failed`를 남기고 Codex 진단(`logs\codex_diag_<단계>.md`)을 받은 뒤 다음 단계로 넘어갑니다. 수동으로 재시도하려면 `.failed`를 지우고 감시 스크립트를 다시 시작합니다. |
| 다른 앱이 VRAM 점유 (llama-server 등) | 감시 스크립트는 **절대 다른 프로세스를 종료하지 않습니다.** 점유 앱 목록을 로그에 남기고 10분마다 다시 확인합니다. 사용자가 직접 닫아야 합니다. |
| 디스크 부족 | `disk_free_GB`(`sims\batch_progress.csv`)와 `Get-PSDrive C`로 확인합니다. 자동 삭제는 하지 않고 사용자에게 보고합니다. 학습 체크포인트는 런마다 수백 MB입니다. |
| Drive 동기화 지연 | `DONE_*`/`runs_r1\DONE`이 늦게 보일 수 있습니다. 감시 스크립트는 10분 간격으로 다시 확인하므로 기다리면 됩니다. 업로드가 멈추면 Google Drive 앱 상태를 확인합니다. |
| 같은 단계가 두 번 실패 | `state\<단계>.failed`에 출력 끝부분이 남습니다. Codex(`gpt-6.3-astra`, 읽기 전용)의 진단은 `logs\codex_diag_<단계>.md`에 저장됩니다. 수정은 사용자의 확인을 받은 뒤 합니다. |
| 노트북 재부팅 | 배치는 §4의 재개 명령, 학습은 `start_watcher.ps1`로 다시 시작합니다. 끝난 단계는 `.done` 파일 때문에 건너뛰고, 진행 중이던 학습은 `last.pt`부터 이어집니다. |

## 6. 사용자가 확인할 수 있는 지표

- `G:\내 드라이브\crashtral-study\data_v1\DONE_E04`, `DONE_E08`, `DONE_E09`, `DONE_E10`, 최종 `DONE`
- `logs\handoff_watch.log`의 `FE batch finished`, `start <단계>`, `done <단계> in X h`, `FAILED`, `waiting: VRAM ...` 줄
- `experiments\laptop\state\*.done` 개수 (전체 19단계 + 1차 라운드 후속 단계)
- `experiments\laptop\runs\sweep_status.csv`(stopped_by, converged, gpu_hours), 각 런의 `run.json`
- `G:\내 드라이브\crashtral-study\runs_r1\DONE`
- 휴대폰에서 보기: Drive의 `crashtral-study\STATUS_laptop.md` (감시 스크립트가 10분마다 갱신, 배치 진도·현재 학습·VRAM/RAM·감시 로그 15줄)

## 7. 규칙

- 해석은 OpenCourant만 사용합니다(LS-DYNA 등 다른 솔버는 쓰지 않습니다).
- 사용자 프로세스(llama-server, 배치, 게시 감시 등)를 종료하지 않습니다. 감시 스크립트 자신만 정지할 수 있습니다.
- 공개 저장소에 비밀정보나 개인 경로를 넣지 않습니다. `632aeea`는 사용자의 명시적 허락 없이 푸시하지 않습니다.
- Codex는 프로젝트 폴더(`C:\SourceCodes\crashtral-study`, 읽기 전용으로 `C:\SourceCodes\crashbench-public`) 안에서만 작업합니다.
- `PYTHONUTF8=1`을 설정하고 `.venv`의 파이썬을 사용합니다. Kaggle 학습 설정과 Oracle 서버는 서버 쪽 인계 문서를 따릅니다.
