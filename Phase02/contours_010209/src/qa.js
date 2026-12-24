const {chromium}=require('/tmp/pwtest/node_modules/playwright'),assert=require('assert'),fs=require('fs')
;(async()=>{let b=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']})
try{
let errors=[],results={},url='file://'+process.cwd()+'/review/CAE-3D.html',p=await b.newPage({viewport:{width:393,height:852},isMobile:true,hasTouch:true}),checks=JSON.parse(fs.readFileSync('work/checks.json'))
p.on('pageerror',e=>errors.push(e.message))
p.on('console',m=>{if(m.type()=='error')errors.push(m.text().slice(0,250))})
p.on('request',r=>{if(r.url().startsWith('http'))errors.push(r.url())})
await p.goto(url);await p.waitForFunction(()=>window.ready==='D01B6')
const shot=async id=>{
 await p.screenshot({path:'work/'+id+'.jpg',quality:92,fullPage:true})
 let o=await p.evaluate(()=>[document.documentElement.scrollWidth,innerWidth])
 assert(o[0]<=o[1],id+' overflow '+o)
}
await shot('mobile-1')
await p.tap('button[data-mode="both"]')
await shot('mobile-2')
await p.selectOption('#model','ts');await p.tap('#prev')
assert(await p.evaluate(()=>j===11&&model=='ts'))
await p.tap('button[data-k="09"]');await p.waitForFunction(()=>window.ready==='P18B')
await p.tap('button[data-mode="both"]');await shot('mobile-9')
await p.tap('button[data-mode="fe"]');await p.tap('#entire');await shot('mobile-full')
await p.setViewportSize({width:1100,height:780})
await p.evaluate(()=>capture('01','fe','B','krr',false,false))
await p.tap('#skin');await p.tap('#entire');await p.tap('#deform');await shot('deform')
await p.evaluate(()=>capture('02','both','B','krr',false,false));await shot('both')
await p.setViewportSize({width:420,height:720})
for(let [name,ref] of Object.entries(checks)){
 const r=await p.evaluate(async name=>{
 let dyn=name[0]=='D';fmt=dyn?'18':name.slice(1,3)
 await change(dyn?name.slice(1,3):'09',name[3])
 if(!loaded||window.ready!=name)throw Error('unloaded '+name)
 M='fe';j=12;whole=deform=false;model='krr';skin=phone();ctx=true;home()
 refresh()
 let top=current[0].top,fe=current[0],ve=values('pred'),ae=values('err')
 let den=0,num=0
 let x=sim.fields.fea,f=sim.fields.krr
 for(let t=0;t<sim.t.length;t++)for(let i=0;i<sim.c*3;i++){
 let a=x[t*sim.n*3+i];den+=a*a;num+=(a-f[t*sim.c*3+i])**2
 }
 for(let meth of phone()?['krr','mlp']:['krr','pod','ct','ts']){
 model=meth
 for(j=0;j<sim.t.length;j++)for(let m of ['fe','pred','err']){
 const y=values(m)
 if(!Number.isFinite(y.top)||!y.val.every(Number.isFinite))throw Error('nonfinite')
 }
 }
 j=12;M='both';refresh()
 return [top,Math.sqrt(num/den),ve.top,ae.top]
 },name)
 assert(Math.abs(r[0]-ref.feMax)<1.e-4, name+' maximum');assert(Math.abs(r[1]-ref.rel)<1.e-6,name+' norm')
 results[name]=r;console.log(name,r.slice(0,2))
}
if(errors.length)throw Error(errors.join('\n'))
fs.writeFileSync('work/verification.txt',JSON.stringify(results,null,2))
console.log('all checks passed')
}finally{await b.close()}})()
