const {chromium}=require('/tmp/pwtest/node_modules/playwright'),fs=require('fs')
;(async()=>{const b=await chromium.launch({args:['--disable-dev-shm-usage']})
try{
let rows=[['01','사이드 멤버','레일 내·외판','6 ms','77.59 mm','80 mm'],['02','범퍼','범퍼 빔','6 ms','66.95 mm','67.5 mm'],['09','휴대폰','뒤판 내면의 면외 변위','4 N','23.99 μm','25 μm']]
function row([k,n,r,t,v,m]){
 return `<section><div class="head"><h2><i>${k}</i>${n}</h2><span>${r}　·　${t}　<strong>최대 ${v}</strong></span></div>
 <article class="r${k}"><div><img src="${k}-orig.png"></div><div><img src="${k}-fe.png"></div></article>
 <footer><span>${k==='01'?'외판을 숨긴 상태':k==='02'?'외장 커버를 숨긴 상태':'사선형 거치대 장착'}</span><label>0 <b></b> ${m}</label></footer></section>`
}
fs.writeFileSync('work/contact.html',`<!doctype html><meta charset="utf-8"><style>
*{box-sizing:border-box}body{margin:0;background:#fff;color:#17354c;font:18px/1.45 "Noto Sans CJK KR",sans-serif}header{background:#112f45;color:white;padding:19px 34px 23px}
header div{color:#8be3cf;font:bold 14px Arial;letter-spacing:2px}h1{font-size:30px;letter-spacing:-1px;margin:4px 0 0}
main{margin:0 24px}nav,.head,footer,article{display:flex;align-items:center;justify-content:space-between}nav{padding:17px 0;font-weight:700;font-size:21px}nav div{width:50%;text-align:center}nav div+div{color:#007269}
section{margin-bottom:17px}.head{background:#edf4f6;border-radius:5px;height:52px;padding:0 18px}
h2{font-size:21px;margin:0}i{color:#05786d;font:700 21px Arial;margin-right:14px}strong{margin-left:8px;color:#086c61}
article{margin:9px 0 6px}article div{width:50%;text-align:center}article div+div{border-left:1px solid #dfebed}img{display:block;width:100%;height:243px;object-fit:contain}
.r09 img{height:300px}footer{color:#4e6474;font-size:16px}footer span,footer label{width:50%;text-align:center}
label{display:flex;align-items:center;justify-content:center;gap:10px}b{height:11px;border-radius:2px;width:67%;background:linear-gradient(90deg,#1839ac,#1379da,#03b9d6,#0bbc8e,#a1d951,#fadc43,#fb872e,#dc3024,#96133f)}
aside{font-size:16px;line-height:1.8;background:#edf4f6;padding:15px 32px 18px}
</style><header><div>CAE　 /　 PHASE 02　　 B안</div><h1>선정한 형상에서 본 변위 분포</h1></header><main>
<nav><div>선정 당시의 조립체</div><div>독립 시험안의 유한요소 해석</div></nav>
${rows.map(row).join('')}</main>
<aside>왼쪽은 부품별 색상입니다. 오른쪽의 회색은 비교 범위 밖이며 파란색은 변위가 작은 곳입니다.<br>
01·02는 9.25 m/s 충돌 초기의 변위 크기입니다. 09는 뒤판 내면 629점의 값을 바깥에서 보이도록 투영했습니다.</aside>`)
const p=await b.newPage({viewport:{width:970,height:820},deviceScaleFactor:1.65})
await p.goto('file://'+process.cwd()+'/work/contact.html')
await p.evaluate(()=>document.fonts.ready)
await p.screenshot({path:'review/CAE-3D.png',fullPage:true})
await p.screenshot({path:'work/preview.jpg',quality:88,scale:'css',fullPage:true})
}finally{await b.close()}})()
