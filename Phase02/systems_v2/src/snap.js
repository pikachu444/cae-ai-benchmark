const {chromium}=require('/tmp/pwtest/node_modules/playwright')
;(async()=>{const b=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']})
try{const p=await b.newPage({viewport:{width:820,height:820}})
p.on('pageerror',e=>console.log('error',e.message));p.on('console',m=>{if(m.type()=='error')console.log(m.text())})
await p.goto('file://'+process.cwd()+'/review/CAE-09-10.html')
for(let i of [0,1]){
 if(i)await p.evaluate(()=>choose(1))
 await p.waitForFunction(n=>window.ready===n,i,{timeout:35000})
 for(let [name,...arg] of [['R','R',false,!i],['A','A'],['B','B'],['E','R',true],['AB','AB']]){
 await p.setViewportSize({width:name=='AB'?1480:840,height:name=='AB'?650:820})
 const info=await p.evaluate(a=>{snap(...a);return [model.no,objects.filter(x=>x.visible).length,ren.info.render.triangles]},arg)
 console.log(name,...info);await p.screenshot({path:'work/'+info[0]+name+'.jpg',quality:93})
 }
}
}finally{await b.close()}})()
