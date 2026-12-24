from pathlib import Path as P
import configparser,requests,hashlib,html,json,itertools
repo='MicroSystemsDesignLab/STAMP2.5D'
commit='f0057520c10292cdf8973fc282c0fbc4bd55a6e5'
root=f'https://raw.githubusercontent.com/{repo}/{commit}/'
files={}
def get(f):
 p=P('raw')/f.split('/')[-1]
 if not p.exists():
  r=requests.get(root+f,timeout=25);r.raise_for_status();p.write_bytes(r.content)
 files[f]={'url':root+f,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
 return p
rows=[]
for k,name in [('multigpu','MultiGPU'),('micro150','Micro150'),('ascend910','Ascend910')]:
 f='configs/sys_'+k+'_wl_stress.cfg'
 p=get(f);c=configparser.ConfigParser(strict=False)
 c.read(p)
 arr=lambda key:list(map(float,c['chiplets'][key].split(',')))
 w=int(c['interposer']['intp_size'])
 chips=list(zip(*[arr(x) for x in ('x','y','widths','heights','powers')]))
 assert len(chips)==int(c['chiplets']['chiplet_count'])
 print(k,w,len(chips),sum(a[4] for a in chips))
 for x,y,a,b,power in chips:assert min(x-a/2,y-b/2,w-x-a/2,w-y-b/2)>=0
 for x,y in itertools.combinations(chips,2):
  assert abs(x[0]-y[0])>=(x[2]+y[2])/2 or abs(x[1]-y[1])>=(x[3]+y[3])/2
 rows.append((name,w,chips,f))
for f in ['src/optimizer/passive_interposer.py','src/architectures/ascend910/server_temp_stress.py','docs/REPRODUCING_RESULTS.md','README.md']:get(f)
P('raw/manifest.json').write_text(json.dumps(files,indent=2))
def draw(row):
 name,w,chips,f=row
 colors={295:'#9f5228',256:'#AD5929',20:'#107c73',14:'#5a7290',105:'#496694',150:'#235580'}
 body=''
 for i,(x,y,a,b,power) in enumerate(chips):
  x*=8;y=(w-y)*8
  body+=f'<rect x="{x-4*a}" y="{y-4*b}" width="{8*a}" height="{8*b}" fill="{colors[power]}" rx="2"/><text x="{x}" y="{y+5}" text-anchor="middle" fill="white" font-size="16" font-weight="bold">{power:.0f} W</text>'
 return f'<div class=card><h3>{name}</h3><div class=sub>{len(chips)}개 칩렛　·　{sum(c[4] for c in chips):.0f} W　·　{w} × {w} mm</div><svg viewBox="-2 -2 404 404" xmlns="http://www.w3.org/2000/svg"><rect width="400" height="400" fill="#eff4f6" stroke="#9eb4bf"/>{body}</svg><a href="https://github.com/{repo}/blob/{commit}/{f}">설정 파일 ↗</a></div>'
doc='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>06 · 07 추가 형상 조사</title><style>
@page{size:1440px 920px;margin:0}*{box-sizing:border-box}body{margin:0;color:#102e3e;background:#edf3f6;font:18px/1.53 "Noto Sans CJK KR",sans-serif;word-break:keep-all;-webkit-print-color-adjust:exact}
section{padding:36px 46px;width:1440px;height:920px;break-after:page}section:last-child{break-after:auto}
header{display:flex;justify-content:space-between;border-bottom:2px solid #b4cbd5;color:#096961;font-size:17px;font-weight:bold;padding-bottom:14px}
h1{font-size:36px;letter-spacing:-1px;margin:14px 0 4px}h3{font-size:24px;margin:0}.sub{font-size:17px;color:#4a6777}a{color:#086a64;text-decoration:none}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:22px 0}.card{padding:18px 24px;border:1px solid #cddde6;border-radius:14px;background:white}svg{width:100%;display:block;margin:14px 0}.row{display:flex;gap:18px;margin:20px 0}.hero{width:63%}.col{width:37%}.row .card{text-align:center;font-size:16px}.row img{object-fit:contain;width:100%;display:block}.hero img{height:478px}.col img{height:207px}.col .card:first-child{margin-bottom:14px}.note{font-size:18px;color:#345368;line-height:1.7}.note b{color:#113447}
</style><section><header><span>CAE　/　02　　 06B　·　주물 하우징 후보</span><span>공개 해석 예제　/　형상 확인</span></header>
<h1>차동기어 하우징의 캐리어와 커버</h1>
<div class=sub>Altair SimLab OS-SL-T 1030　·　표면 절점 55,525개　·　삼각형 111,114개　·　원본 주철</div>
<div class=row><div class="card hero"><img src="06-main.jpg">커버와 본체의 결합 위치를 보여 주기 위해 간격을 벌린 모습</div>
<div class=col><div class=card><img src="06-detail.jpg">캐리어 내부와 플랜지</div><div class=card><img src="06-mesh.jpg">GDA에서 추출한 표면 삼각형</div></div></div>
<div class=note><b>형상 근거　</b>캐리어 93,850면과 커버 17,264면으로 분리했습니다. 각 부품에서 모든 모서리는 두 삼각형이 공유합니다.<br>
<b>적용 한계　</b>주철 예제입니다. 볼트 10개는 튜토리얼에서 생성하며 체적 메시, 접촉과 조임력은 이 그림에서 검증하지 않았습니다.<br>
<a href="https://help.altair.com/hwsolvers/os/topics/solvers/os/simlab_frequency_response_analysis_tutorial_intro_r.htm">Altair 원본 튜토리얼 ↗</a>　　 <a href="https://help.altair.com/simulation/tutorials/hwsolvers/optistruct/OS-SL-T-1030/Differential_Housing.zip">GDA 원본 ZIP ↗</a></div></section>
<section><header><span>CAE　/　02　　 07B　·　2.5D 패키지 연구 후보</span><span>공개 입력값　/　평면 배치</span></header>
<h1>칩렛 크기와 위치가 다른 세 가지 배치</h1>
<div class=sub>STAMP2.5D의 공개 설정에서 중심 좌표와 치수를 읽어 같은 축척으로 그렸습니다. 숫자와 색은 입력 전력입니다.</div>
<div class=grid>'''+''.join(draw(row) for row in rows)+'''</div><div class=note>
<b>자료 범위　</b>공개 연구용 배치입니다. 제조사 양산 도면과 실측 변형은 확인되지 않았습니다. 어떤 해석이나 학습도 실행하지 않았습니다.<br>
<b>치수 차이　</b>Ascend910은 논문에서 45 × 45 mm, 공개 설정에서 50 × 50 mm입니다. 위 그림은 설정 파일을 따릅니다.<br>
<a href="https://github.com/MicroSystemsDesignLab/STAMP2.5D">연구 코드 및 입력 ↗</a>　　 <a href="https://arxiv.org/html/2504.21140v1">논문과 실험 조건 ↗</a></div></section></html>'''
P('build/layout.html').write_text(doc)
extra='''<section><header><span>CAE　/　02　　 07C　·　전력반도체 후보</span><span>COMSOL 공개 예제　/　공식 그림</span></header>
<h1>본딩 와이어와 전극이 보이는 고출력 IGBT 모듈</h1>
<div class=sub>COMSOL 121521　·　1,200 V / 1,800 A　·　모듈을 6개 구역으로 나누어 전류와 온도를 계산한 예제입니다.</div>
<div class=row><div class="card hero" style="width:55%"><img src="figure1.jpg">모듈 전체와 방열판　·　COMSOL 공식 설명서 그림 1</div>
<div class="card hero" style="width:45%"><img src="figure2.jpg">한 구역의 다이, 본딩 와이어와 전극　·　같은 설명서 그림 2</div></div>
<div class=note><b>형상 검토　</b>산업 규모의 전기·열 해석 예제입니다. 공식 문서의 그림을 확인했으며 원본 MPH 파일 내부와 구조 변위는 검증하지 않았습니다.<br>
<b>구조 해석 대안　</b>별도 모델 124191은 고온·고습에서 패키지의 열응력과 흡습 팽창을 다룹니다. 위 그림과는 다른 형상입니다.<br>
<a href="https://www.comsol.com/model/thermal-analysis-of-a-high-power-igbt-module-121521">전기·열 모델 121521 ↗</a>　　 <a href="https://www.comsol.com/model/download/1497891/models.acdc.igbt_joule_heating.pdf#page=2">COMSOL 원문 및 그림 ↗</a>　　 <a href="https://www.comsol.com/model/stress-analysis-of-an-igbt-module-under-the-highly-accelerated-stress-test-hast-condition-124191">고온·고습 구조 모델 124191 ↗</a></div></section>'''
doc=doc.replace('</html>',extra+'</html>').replace('제조사 양산 도면과 실측 변형은 확인되지 않았습니다. 어떤 해석이나 학습도 실행하지 않았습니다.', 'Ascend910 코드에서는 각 칩의 네 모서리와 중앙에만 미세 범프를 두어 접합부를 단순화했습니다.')
P('build/layout.html').write_text(doc)
