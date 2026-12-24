from catalog import *
import json,html,pathlib as p
P=p.Path
main=['01','02','03','free','05','ro','07','fw']
meta={k:json.loads(P('build/'+k+'.json').read_bytes()) for k in entries}
css="""
@page{size:1440px 960px;margin:0}*{box-sizing:border-box}body{margin:0;background:#dde5eb;color:#122f40;font:18px/1.5 'Noto Sans CJK KR','NanumGothic',sans-serif;word-break:keep-all;-webkit-print-color-adjust:exact}
section{height:960px;width:1440px;position:relative;break-after:page;background:#f1f5f7;padding:36px 48px;overflow:hidden}section:last-child{break-after:auto}
header,footer,.spread,.flex{display:flex;justify-content:space-between;align-items:center;gap:20px}
header{padding-bottom:14px;border-bottom:2px solid #b9cdd6;color:#356277;font:bold 16px monospace;letter-spacing:1px}
footer{position:absolute;left:48px;right:48px;bottom:24px;line-height:25px;height:36px;padding-top:12px;border-top:1px solid #b9cdd6;color:#547080;font-size:15px}
b.num{background:#0a706b;color:white;border-radius:6px;display:inline-block;margin-right:10px;padding:3px 8px;font:600 17px monospace}
h1,h2,h3,p{margin:0}h1{font-size:37px;letter-spacing:-1.2px}h2{font-size:22px;letter-spacing:-.6px}h3{font-size:19px;color:#096c66;margin-bottom:8px}
small{font-size:15px;color:#536c7e}a{color:#076761;text-decoration:none}p{font-size:18px;color:#435f72}
.heading{margin:22px 0 20px}.tiles{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}.tile,figure,.info,.ref{border:1px solid #dbe5ea;background:#fff;border-radius:13px;margin:0;overflow:hidden}
.tile{height:328px;padding:18px 15px}.tile h2{font-size:20px;white-space:nowrap}.tile img{width:100%;height:202px;object-fit:contain;display:block}.tile p{font-size:15px;color:#0d7067;font-weight:bold}.tile small{font-size:14px}
.spread{align-items:stretch;height:435px}.spread figure{width:58%}.info{width:42%;padding:21px 23px}figure{position:relative;text-align:center}figure img{width:100%;height:calc(100% - 40px);display:block;object-fit:contain}figcaption{position:absolute;bottom:0;left:0;right:0;text-align:left;padding:8px 16px;font-size:15px;color:#34536a;border-top:1px solid #edf1f4;height:40px}
.sub{display:grid;gap:16px;grid-template-columns:repeat(3,1fr);margin-top:15px}.sub figure{height:259px}
.data{display:flex;gap:22px;justify-content:flex-start;margin:0 0 10px}.data b{display:block;font:bold 23px Arial;margin-top:3px}.data>div{margin-right:6px}
.leg{display:flex;flex-wrap:wrap;column-gap:14px;row-gap:5px;border-top:1px solid #dfe6e9;padding-top:12px;margin-top:14px;font-size:15px}
.leg span{display:flex;align-items:center;gap:6px}.leg i{display:inline-block;width:11px;height:11px;border-radius:2px}.limit{padding:12px 14px;background:#fff5e3;color:#795420;margin-top:14px;font-size:16px;border-radius:7px}
.info p{font-size:17px}.info h3{margin-top:13px;margin-bottom:3px}.ref{padding:23px 26px}.two{display:grid;grid-template-columns:1fr 1fr;gap:18px}.two figure{height:466px}.ref p{margin-bottom:7px}.rec{background:#0c3945;color:white;border-radius:9px;padding:15px 22px;line-height:1.6}
"""
colors=['#3976a4','#18a490','#eb8639','#455974','#9578bb','#c45565','#90b2c8','#b7a06c','#728c96']
pages=[]
def page(title,sub,content,foot='색상은 부품군을 나타냅니다. 변형이나 응력 결과는 포함하지 않았습니다.',src=''):
 num=len(pages)+1
 pages.append(f'<section><header><span>CAE　/　02　　GEOMETRY REVIEW</span><span>형상 검토용　·　해석 및 학습 전</span></header><div class="flex heading"><h1>{title}</h1><p>{sub}</p></div>{content}<footer><span>{foot}</span><span>{src}　　 {num:02d}　/　@@</span></footer></section>')
def src(k):return f'<a href="{entries[k]["url"]}">{entries[k]["source"]} ↗</a>'
def fig(k,mode,caption):return f'<figure><img src="{k}-{mode}.jpg"><figcaption>{caption}</figcaption></figure>'
def fmt(n):return f'{n:,}'
def nm(k):return '<b class=num>'+entries[k]['num']+'</b>'+entries[k]['title']
def info(k):
 m=meta[k];d=entries[k]
 counts=([('선택 파트',len(m['parts'])),('절점',m['nodes']),('요소',m['elements']),('재료 ID',m['materials'])] if m.get('nodes') else [('표시 형상',len(m['parts'])),('표시 삼각형',m['triangles'])])
 if k=='07':counts[0]=('재료 영역',4)
 dims=' × '.join(str(round(y-x,3 if k=='07' else 1)) for x,y in zip(m['low'],m['high']))
 return '<div class=info><div class=data>'+''.join(f'<div><small>{label}</small><b>{fmt(n)}</b></div>' for label,n in counts)+'</div><small>원본 범위　'+dims+' mm'+('　·　1/8 섹터' if k=='07' else '')+'</small><div class=leg>'+''.join(f'<span><i style="background:{colors[d["colors"][j]]}"></i>{g}</span>' for j,g in enumerate(m['groups']))+'</div><h3>살펴볼 부분</h3><p>'+d['aim']+'</p><div class=limit>'+d['limit']+'</div></div>'
def grid(k):
 d=entries[k];m=meta[k]
 a=(f'{len(m["parts"])}개 파트　·　{fmt(m["elements"])}개 요소' if m.get('nodes') else f'STEP　·　표시 형상 {fmt(len(m["parts"]))}개')
 if k=='07':a='1/8 원본　·　57,134개 절점'
 return f'<div class=tile><h2>{nm(k)}</h2><img src="{k}-main.jpg"><p>{a}</p><small>{d["desc"]}</small></div>'
page('공개 설계 자료로 보는 8개 예제','원본 형상과 선택한 부품을 먼저 확인합니다.','<div class=tiles>'+''.join(grid(k) for k in main)+'</div>','대표 그림은 내부가 보이도록 일부 부품을 숨기거나 분리했습니다. 07은 대칭으로 펼친 모습입니다.')
caps={
'01':['레일 내판 쪽에서 본 보강 구조','내판과 내부 보강판 3개'],
'02':['커버와 커버 마운트를 숨긴 범퍼 후면','박스와 끝판을 측면에서 본 모습'],
'03':['폼과 트림을 숨긴 앞문 안쪽','충돌 방지 빔과 윈도 기구'],
'05':['외장 패널을 숨긴 전방 차체','범퍼에서 좌우 레일까지 이어지는 골격'],
'free':['상부 커버를 숨기고 부품 간격을 벌린 모습','셀과 버스바, 냉각판 배치'],
'pack':['외함을 숨긴 10P 팩','셀과 구리 연결판'],
'ro':['본체와 뚜껑의 체결 위치','뚜껑을 제거한 주조 본체'],
'07':['원본을 여덟 방향으로 펼친 모습 · 언더필 숨김','솔더 범프 확대 · 대칭 복원 · 높이 0.075 mm'],
'fw':['상판과 화면을 숨긴 키보드 조립부','덮개와 화면을 제외한 하부 조립부']}
def detail(k):
 d=entries[k];c=caps.get(k,[d['desc'],''])
 shots=[('assembly','전체 조립 위치'),('split','부품군 분해 · 간격은 설명용'),('cut','절단 보기 · 단면은 개방 상태')]
 if k in main:
  shots[0]=('detail',c[1])
 if k in ['01','02','03','05']:shots[2]=('mesh','선택한 원본 FE 표면 요소선')
 if k=='07':shots[1:]=[('mesh','원본 1/8 영역 · 입체 요소 표면'),('cut','대칭 복제 후 절단 · 언더필 포함')]
 if k=='fw':shots[0]=('assembly','닫힌 노트북의 전체 외관')
 if k=='free':shots[1]=('split','층별 분해 · 커버 포함')
 notes=('선택한 파트의 절점과 요소만 집계했습니다. 접촉과 연결 상태는 미검증입니다.' if k in ['01','02','03','05'] else '표시 형상 수는 조립 위치별로 센 개수입니다. 표시 삼각형은 CAD 렌더링용입니다.')
 if k=='07':notes='입체 요소 11,558개와 접촉·타깃 요소 5,000개가 원본에 있습니다. 입체 요소 표면만 표시합니다.'
 page(nm(k),d['desc'],'<div class=spread>'+fig(k,'main',c[0])+info(k)+'</div><div class=sub>'+''.join(fig(k,*s) for s in shots)+'</div>',notes,src(k))
for k in ['01','02','03','free','pack','05','ro']:detail(k)
page('<b class=num>06B</b>차동기어 하우징','Altair의 SimLab 튜토리얼에 실린 원본 그림',f'''<div class=two><figure><img src="../raw/select_fixed_constraint_faces.png"><figcaption>캐리어 · 리브와 구속 위치 표시</figcaption></figure><figure><img src="../raw/select_face.png"><figcaption>커버 · 압력 작용면과 볼트 자리</figcaption></figure></div>
<div class=ref style="margin-top:20px"><h3>자동차 하우징 대안</h3><p>캐리어와 커버를 볼트 10개로 체결하는 진동 해석 예제입니다. 외형과 리브가 복잡하고 플랜지 체결을 확인하기 좋습니다. 원본은 주철로 설정돼 있어 알루미늄 제품과 재료가 다릅니다.</p>
<p>원본 GDA 파일은 보관했습니다. 전용 형식을 이 환경에서 변환하지 못해 3D 회전 기능은 제공하지 않습니다. 위 그림은 Altair의 예제 설명용이며 이번 작업의 해석 결과가 아닙니다.</p></div>''','그림 출처　Altair · OS-SL-T 1030 · Preloaded Modal Frequency Response Analysis',f'<a href="{A}">공식 자료 ↗</a>')
for k in ['07','fw','batt','disp','hinge']:detail(k)
page('설계 근거와 확인 범위','01–08　/　원본과 비교 자료',f'''<div class=two>
<div class=ref><h3>01 · 02 · 03 · 05　실차 상세 입력</h3>
<p><a href="{Y}">GMU CCSA 2010 Yaris 상세 v2j ↗</a>의 940개 파트 중 이름과 위치로 골랐습니다. 전방 차체는 레일과 범퍼를 포함해 일부 형상이 중복됩니다. 네 결과를 독립 차종으로 합산하지 않습니다.</p>
<p>보관한 <a href="https://www.ccsa.gmu.edu/models/2012-toyota-camry/">Camry v5a ↗</a>는 다른 차종의 후보입니다. 이번에 분해한 차량은 Yaris입니다.</p></div>
<div class=ref><h3>AI 학습 및 테스트 이력이 확인된 자료</h3><p><a href="{R}">Crashtral 논문 부록 I.1 ↗</a>은 SHIFT-Crash를 사용했습니다. Yaris 저해상도 전차량의 전방 레일 길이, 캐빈 길이, 차폭, 루프 높이와 레일 두께·항복강도를 바꿨습니다.</p>
<p><a href="{S}">100건 샘플 ↗</a>도 접근 조건 동의가 필요합니다. 이용조건에 동의하거나 데이터를 내려받지 않았습니다. 전체 모델의 해석값을 추출한 부품에 옮기지 않았습니다.</p></div>
<div class=ref><h3>04 · 06 · 07 · 08　원본 파일과 한계</h3><p>FreeTwinEV D3.1과 Framework Computer의 CAD는 CC BY 4.0 자료입니다. 표시용 삼각형으로 변환하고 부품별 색상과 간격을 조정했습니다. 원본 파일과 모델별 링크는 별첨 색인에 수록했습니다.</p><p>ROSE의 제품 형상과 Altair의 예제, Ansys의 플립칩은 목적이 다릅니다. 이 파일들로 같은 AI 실험을 수행한 이력은 확인하지 못했습니다.</p></div>
<div class=ref><h3>검토실 사용 방법</h3><p>HTML을 내려받아 최신 Chrome이나 Edge로 여세요. 드래그로 회전하고 휠로 확대합니다. 부품을 누르면 원본 이름이 표시됩니다. 목록을 선택하면 해당 부품만 볼 수 있습니다.</p><p>단면 버튼은 X, Y, Z, 끄기 순서입니다. 분해도 간격과 부품군 색상은 식별용입니다. CAD 표시 삼각형은 해석 메시가 아닙니다.</p></div>
</div><div class=rec style="margin-top:20px">형상 승인 전 단계입니다. 구조 해석, 학습, 모델 추론, 데이터셋 제출은 수행하지 않았습니다.</div>''','원본 위치와 SHA-256은 sources.csv, 표시 형상은 parts.csv를 참조하세요.')
P('build/book.html').write_text('<!DOCTYPE html><html lang=ko><meta charset=utf-8><title>CAE 02 · 형상 검토 자료</title><style>'+css+'</style>'+''.join(pages).replace('@@',f'{len(pages):02d}')+'</html>')
