const {chromium}=require('/tmp/pwtest/node_modules/playwright')
;(async()=>{
const b=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']})
try{
 const p=await b.newPage({viewport:{width:1150,height:640}})
 p.on('pageerror',e=>console.log('error',e.message));p.on('console',m=>{if(m.type()=='error')console.log(m.text().slice(0,440))})
 await p.goto('file://'+process.cwd()+'/review/CAE-3D.html')
 await p.waitForFunction(()=>window.ready,undefined,{timeout:25000})
 console.log('ready',await p.evaluate(()=>window.ready))
 await p.screenshot({path:'work/desktop.jpg',quality:94,fullPage:true})
 for(let k of ['01','02','09']){
  await p.setViewportSize({width:k=='09'?650:1080,height:k=='09'?780:590})
  for(let m of ['fe','orig','full']){
   await p.evaluate(([k,m])=>capture(k,m=='full'?'fe':m,'B','krr',m=='full'),[k,m])
   console.log(k,m,await p.evaluate(()=>[$('max').textContent,ren.info.render.triangles,objects.filter(o=>o.visible).length]))
   await p.screenshot({path:'work/'+k+'-'+m+'.png'})
   if(m=='fe')await p.screenshot({path:'work/'+k+'-poster.jpg',quality:94})
  }
 }
}finally{await b.close()}})()
