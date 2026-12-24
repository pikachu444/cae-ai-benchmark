const {chromium}=require('/tmp/pwtest/node_modules/playwright'),fs=require('fs'),a=require('./cases.json')
const theme=['횡격판 4개와 절곡 웹을 넣은 레일','2단 4셀 크래시박스와 경사 연결판','단일 빔을 상하 이중 빔과 사재로 교체','24셀 모듈 2개를 분리하는 하부 트레이','좌우 타워를 잇는 삼각 보강대','방사 리브와 분리식 중앙 점검 캡','적층 다이와 열확산판·방열 핀','힌지 보와 대각 프레임으로 뒤판 분리']
const sizes=['삽입 길이 99 mm　·　횡격판 두께 2 mm','후방 단면 75 × 89 mm　·　전방 단면 65 × 77 mm','양 끝 사이 X 방향 거리 872 mm　·　최대 빔 중심 간격 209 mm','모듈 중심 간격 218 mm　·　하부 보호판 454 × 218 × 4 mm','타워 링 중심 간격 1,128 mm　·　링 외경 100 mm','커버 벽 두께 6 mm　·　점검구 지름 48 mm','기판 58 × 58 mm　·　패키지 전체 높이 13.8 mm','후면 스킨 두께 0.9 mm　·　전단 프레임 두께 3.4 mm']
const src=k=>'<img src="'+k+'.jpg">'
let css=`
*{box-sizing:border-box}body{margin:0;background:#ebf1f3;color:#142f42;font-family:"Noto Sans CJK KR",sans-serif;word-break:keep-all;-webkit-print-color-adjust:exact}
#summary{width:1480px;padding:40px;background:#eaf0f2}
header,footer,section>div:first-child,.bar,.ln{display:flex;align-items:center;justify-content:space-between}header,.brand{font:700 18px Arial;letter-spacing:2px;color:#105b62}header span, .micro{font:500 17px "Noto Sans CJK KR";letter-spacing:0;color:#516779}
h1,h2,h3,p{margin:0}h1{font-size:44px;letter-spacing:-1.6px;line-height:1.34}
#summary h1{font-size:53px;margin:12px 0 21px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
section{border-radius:14px;background:white;padding:18px 20px 12px}
section>div:first-child{justify-content:flex-start;gap:16px;line-height:1}
section b,.label b{background:#104750;color:white;font:700 23px Arial;padding:7px 10px;border-radius:6px}
h2{font-size:28px;letter-spacing:-1.2px}
section p{font-size:23px;margin:8px 0 6px;color:#21616a;font-weight:500}
.pair{display:grid;grid-template-columns:49% 51%;align-items:center;height:224px}
.pair img{width:100%;height:222px;object-fit:contain}
.pair img:last-child{border-left:1px solid #e2e9eb;padding-left:9px}
.bottom{margin:22px 2px 0;color:#476070;font-size:20px;display:flex;justify-content:space-between}
@page{size:1440px 1030px;margin:0}
@media print{#summary{display:none}}
article{width:1440px;height:1030px;break-after:page;background:#f0f4f5;padding:34px 42px 25px;position:relative;overflow:hidden}
article:last-child{break-after:auto}
article .bar{margin:0 0 12px;font-weight:700;font-size:20px;color:#155864;line-height:1.4}article .bar b{font:700 23px Arial;color:#068080;margin-right:13px}a{font-size:17px;color:#12636c;font-weight:500;text-underline-offset:5px}
article h1{font-size:39px;margin:0 0 22px}
.ab{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.panel{border-radius:12px;background:white;overflow:hidden;border:1px solid #dce4e7}
.label{display:flex;align-items:center;gap:14px;border-bottom:1px solid #dce4e7;font-weight:700;letter-spacing:-.5px;font-size:21px;padding:14px 19px;line-height:1.4}
.label b{font-size:19px;padding:5px 9px;background:#32577a}.pro b{background:#b64e20}
.ab img{width:100%;height:395px;object-fit:contain;display:block;margin:5px auto 12px}
.details{display:grid;grid-template-columns:528px 1fr;gap:24px;margin:18px 0 0}
.focus{font-size:18px;color:#17505a;text-align:center;font-weight:700;padding:10px 10px 12px;align-self:start}
.focus img{display:block;width:100%;height:270px;object-fit:contain;margin:0 auto 6px}
dl{margin:0;display:flex;flex-direction:column;justify-content:space-between;padding:1px 0 6px}
.row{display:grid;grid-template-columns:119px 1fr;font-size:18.5px;line-height:1.52;letter-spacing:-.38px}
dt{color:#006d70;font-weight:700}dd{margin:0}.row:last-child dd{color:#476072}
footer{border-top:1px solid #afc0c6;position:absolute;left:42px;right:42px;bottom:21px;padding-top:12px;font-size:16px;line-height:1.3;color:#415e6e}
footer b{color:#0e555f;letter-spacing:1.5px;font:700 16px Arial}
`
const doc='<!DOCTYPE html><html lang="ko"><meta charset=utf-8><title>구조 변경 8안 | 설계 검토</title><style>'+css+'</style><body>'
const overview='<div id="summary"><header>CAE　 /　 PHASE 02<span>형상 검토용　 ·　 해석 및 학습 전</span></header><h1>8개 예제의 구조 변경안</h1><div class="grid">'+a.map((d,i)=>'<section><div><b>'+d.no+'</b><h2>'+d.name+'</h2></div><p>'+theme[i]+'</p><div class="pair">'+src(d.no+'-B-main')+src(d.no+'-B-detail')+'</div></section>').join('')+'</div><div class="bottom"><span>각 칸의 왼쪽은 변경 후 조립 모습, 오른쪽은 상세 또는 분해도입니다.</span><span>실제 축척과 다름　·　성능 미평가</span></div></div>'
const pair=(d,k)=>'<div class="panel"><div class="label '+(k=='B'?'pro':'')+'"><b>'+k+'</b>'+d[k.toLowerCase()]+'</div>'+src(d.no+'-'+k+'-main')+'</div>'
const row=(name,v)=>'<div class="row"><dt>'+name+'</dt><dd>'+v+'</dd></div>'
const pages=a.map((d,i)=>'<article><div class="bar"><span><b>'+d.no+'</b>'+d.name+'</span><a href="'+d.url+'">'+d.src+'　↗</a></div><h1>'+d.theme+'</h1><div class="ab">'+pair(d,'A')+pair(d,'B')+'</div><div class="details"><div class="panel focus">'+src(d.no+'-B-detail')+d.caption+'</div><dl>'+row('구조 변경',d.body)+row('주요 치수',sizes[i])+row('변경 변수',d.vars)+row('검토 질문',d.test)+row('설계 한계',d.note)+'</dl></div><footer><b>CAE　 /　 PHASE 02</b><span>각 화면은 개별 배율　·　형상 검토 단계　·　해석 및 학습 전</span><span>STEP　'+(i==6?'기준 포함':'변경 부품')+'　'+d.count+'개 솔리드　　 '+d.no+' / 08</span></footer></article>').join('')
;(async()=>{fs.writeFileSync('work/book.html',doc+overview+pages+'</body></html>')
let b=await chromium.launch();try{let p=await b.newPage({viewport:{width:1500,height:1050}})
await p.goto('file://'+process.cwd()+'/work/book.html');await p.evaluate(()=>document.fonts.ready)
console.log(await p.evaluate(()=>[Array.from(document.querySelectorAll('article')).map(x=>{let b=k=>x.querySelector(k).getBoundingClientRect();return [b('footer').top-b('.details').bottom,b('h1').height,b('.label').height]}),[...document.images].filter(t=>!t.naturalWidth).map(t=>t.src)]))
await p.locator('#summary').screenshot({path:'review/CAE-8.png'})
await p.locator('article').nth(2).screenshot({path:'work/page.png'})
await p.pdf({path:'review/CAE-8.pdf',preferCSSPageSize:true,printBackground:true})}finally{await b.close()}})()
