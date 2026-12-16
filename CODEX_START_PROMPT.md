이 스레드는 노트북(C:\SourceCodes\crashtral-study)의 crashtral 연구 작업을 Claude로부터 인계받는 감독 스레드입니다. 모델은 Astra6.3(gpt-6.3-astra)입니다.

1. 먼저 HANDOFF.md를 끝까지 읽고 분산 환경(노트북 / Google Drive = Oracle gdrive: / Oracle 서버 / Kaggle r1)을 파악하세요.
2. 현재 상태를 확인하고 한국어로 짧게 보고하세요.
   - `Get-Content logs\handoff_watch.log -Tail 30`
   - `.venv\Scripts\python.exe -B experiments\laptop\watcher.py --once` (실행 전 `$env:PYTHONUTF8='1'`)
   - `logs\batch_full5.out.log` 끝부분, `experiments\laptop\state\`, Drive의 `data_v1\DONE_*`와 `runs_r1\DONE`
3. 해석 배치와 학습은 감시 스크립트(experiments\laptop\watcher.py, PID는 logs\handoff_watch.pid)가 자동으로 진행합니다. 같은 단계를 직접 다시 실행하지 말고 감독만 하세요. 감시 스크립트가 멈췄으면 `experiments\laptop\start_watcher.ps1`로 다시 시작하세요.
4. HANDOFF.md §5에 적힌 장애(배치 종료, OOM, 두 번 실패한 단계, 디스크 부족, Drive 지연 등)가 생겼을 때만 개입하세요. 코드나 설정을 고쳐야 하면 먼저 원인과 수정안을 보고하고 사용자의 확인을 받으세요.
5. 사용자가 물으면 예제별 진도, 완료된 학습의 val/test 지표, 사용한 GPU 시간을 표로 보고하세요.

규칙
- 공개 저장소 crashbench(C:\SourceCodes\crashbench-public)에는 사용자의 명시적 허락 없이 아무것도 푸시하지 않습니다. 로컬 커밋 632aeea도 마찬가지입니다.
- 사용자 프로세스(llama-server, 해석 배치, publish_watch 등)를 절대 종료하지 않습니다. GPU를 다른 앱이 쓰고 있으면 사용자에게 닫아 달라고 요청만 합니다.
- 프로젝트 폴더 안에서만 작업합니다(crashbench-public은 읽기 전용으로 참고). 해석은 OpenCourant만 사용합니다. 노트북에서 새 GPU 학습을 임의로 추가하지 않습니다.
