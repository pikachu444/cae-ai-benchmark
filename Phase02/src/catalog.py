Y='https://www.ccsa.gmu.edu/models/2010-toyota-yaris/'
F='https://github.com/FrameworkComputer/Framework-Laptop-13'
A='https://help.altair.com/hwsolvers/os/topics/solvers/os/simlab_frequency_response_analysis_tutorial_intro_r.htm'
S='https://huggingface.co/datasets/luminary-shift/SHIFT-Crash-sample'
R='https://arxiv.org/html/2612.04257v1#A9.SS1'
C='https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/ans_tec/tecleadfreecreepinput.html'
B='https://zenodo.org/records/19915213'
entries={}
def reg(k,num,title,desc,file,source,url,aim,limit,cam,colors,hidden=(),ex=0):
 entries[k]=dict(k=k,num=num,title=title,desc=desc,file=file,source=source,url=url,aim=aim,limit=limit,cam=cam,colors=colors,hidden=list(hidden),ex=ex)
y='GMU CCSA · 2010 Toyota Yaris v2j'
reg('01','01','프런트 사이드 멤버','좌측 레일과 마운트','yaris.zip',y,Y,'내·외판 사이의 보강판 3개와 전단 연결부를 확인하세요. 단면 높이, 비드 깊이와 보강판 길이가 변경 후보입니다.','좌측 레일 중심의 선택 집합입니다. 차체 결합부의 경계조건과 용접 연결은 아직 검증하지 않았습니다.',[.52,-1,.7],[0,1,2,4,3],[],.23)
reg('02','02','범퍼 어셈블리','빔과 좌우 박스','yaris.zip',y,Y,'외장 커버를 숨기면 빔 뒤쪽의 박스와 끝판이 드러납니다. 빔 곡률과 박스 단면, 장착 위치를 비교할 수 있습니다.','박스는 부품 이름과 위치를 기준으로 묶었습니다. 원본 전체 차량의 충돌 결과를 이 부분 조립체의 결과로 쓸 수 없습니다.',[-1,-.42,.61],[0,2,1,4,5,6],[4,5])
reg('03','03','앞문 어셈블리','내·외판과 충돌 방지 빔','yaris.zip',y,Y,'내판의 서비스 홀과 힌지, 창문 기구를 살펴보세요. 내판을 숨기면 외판 안쪽의 충돌 방지 빔이 보입니다.','좌측 앞문 주변 파트를 골랐습니다. 차체측 걸쇠와 접촉, 창문 작동 상태는 검증하지 않았습니다.',[.38,-1,.18],[0,6,2,1,4,5,7,3],[7])
reg('free','04','배터리 모듈','6S4P · 냉각판과 셀','free.zip','FreeTwinEV · D3.1 · CC BY 4.0',B,'P45B 셀 24개와 상하 홀더, 버스바, 와이어 본드, 냉각판 유로를 분리해 보세요. 셀 간격과 냉각판 배치가 변경 후보입니다.','6S4P 모듈입니다. 완성차 팩의 트레이, 차체 체결부와 크로스멤버는 포함되지 않습니다.',[.65,-1,.74],[0,2,1,4,6,3,5,7],[4],.2)
reg('pack','04B','배터리 팩 비교 후보','OpenPPG · 240개 셀 형상','pack.step','OpenPPG · SP140 V1–V2','https://github.com/openppg/sp140-hardware','외함을 끄고 홀더와 구리 연결판을 살펴보세요. 원통형 셀 배열과 체결 구조를 확인할 비교 후보입니다.','전동 패러모터용 팩입니다. 자동차 하부 팩과 용도와 장착 방식이 다릅니다.',[1,-.48,.84],[1,0,2,3,6,5,4],[4],.3)
reg('05','05','차량 전방 차체','전방 구조와 대시 패널','yaris.zip',y,Y,'범퍼에서 좌우 레일과 대시 패널로 이어지는 구조를 보세요. 좌우 레일 간격, 길이와 보강재 구성이 설계 후보입니다.','상세 모델의 일부입니다. SHIFT-Crash는 별도 저해상도 전차량 모델을 사용했습니다. 좌표나 결과를 그대로 대응시키지 않습니다.',[1,-.85,.68],[0,2,1,4,3,5,6,7,8],[8])
reg('ro','06','주조 하우징','Aluform 042028070','ro.step','ROSE Systemtechnik · AlSi12 (Fe)','https://www.rose-systemtechnik.com/en/products/industrial-enclosures/standard-enclosures/aluminium-enclosures/aluform/','뚜껑을 열어 바닥과 측벽의 보스, 구멍과 밀봉부를 확인하세요. 보스 높이와 배치, 체결공 형상이 변경 후보입니다.','실제 다이캐스팅 제품이지만 외형은 상자형입니다. 곡면이 많은 차동기어 하우징과도 비교가 필요합니다.',[.4,-1,.86],[2,0,6,1],[],.78)
reg('07','07','플립칩 패키지','솔더 범프 및 언더필','chip.zip','Ansys · MAPDL Technology Showcase 35',C,'솔더 확대 버튼으로 대칭면의 범프를 살펴보세요. 1/8 원본에는 범프 절반이 여섯 곳에 있습니다. 솔더 배열과 기판·칩 치수의 변경을 검토합니다.','단일 칩입니다. 접촉·타깃 요소를 제외한 SOLID90 요소의 모서리 절점으로 표면을 표시했습니다. 대칭 복제는 시각화 전용입니다.',[.55,-1,.42],[2,0,5,3],[2],.7)
reg('fw','08','노트북 어셈블리','Framework Laptop 13','fw.step','Framework Computer · CC BY 4.0',F,'덮개와 베젤, 키보드, 하부 케이스를 분리해 보세요. 배터리·디스플레이·우측 힌지의 별도 상세 CAD도 열 수 있습니다.','제조사 외관 및 주요 모듈 CAD입니다. 내부 실장품 전체가 없으며 별도 파일은 조립 정합을 확인하기 전까지 분리해 봅니다.',[.54,-1,.67],[2,3,0,4,6,7,1,5],[5,6],.12)
reg('batt','08B','노트북 배터리','Framework · 배터리 상세','batt.step','Framework Computer · CC BY 4.0',F,'셀 4개, 프레임, PCB, 배선과 연결부의 배치를 확인하세요.','별도 배터리 CAD입니다. 회로 및 셀 내부 변형은 표현하지 않습니다.',[.25,-1,1.25],[0,1,2,4],[],.45)
reg('disp','08C','디스플레이 모듈','Framework · 패널 상세','disp.step','Framework Computer · CC BY 4.0',F,'패널과 좌우 브래킷, 접착층, 케이블을 분리해 볼 수 있습니다.','모델명과 위치에 따른 그룹이며 접착층의 물성은 확인되지 않았습니다.',[.45,-1,.95],[0,2,1,4],[],.6)
reg('hinge','08D','오른쪽 힌지','Framework · 힌지 상세','hinge.step','Framework Computer · CC BY 4.0',F,'축과 양측 브래킷, 리벳의 상대 위치를 살펴보세요.','기하 배치만 표시합니다. 마찰 토크와 작동 범위는 확인되지 않았습니다.',[.52,-1,.62],[1,0,4,2],[],.38)
