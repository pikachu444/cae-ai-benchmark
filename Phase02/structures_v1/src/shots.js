const {chromium}=require('/tmp/pwtest/node_modules/playwright'),fs=require('fs')
;(async()=>{let b=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']});try{
let p=await b.newPage({viewport:{width:1100,height:800}})
p.on('pageerror',e=>console.error('ERROR',e.message));p.on('console',m=>{if (m.type()=='error')console.error(m.text())})
await p.goto('file://'+process.cwd()+'/review/CAE-8.html')
for (let j of process.argv.slice(2)){
 let n=Number(j)-1
 if(n||j!==process.argv[2])await p.evaluate(i=>choose(i),n)
 await p.waitForFunction(i=>window.ready===i,n,{timeout:75000})
 let poses=[['A','main'],['B','main'],['B','detail'],['AB','main']]
 for(let [v,pose] of poses){
 const no=j.padStart(2,'0'),path='work/'+no+'-'+v+'-'+pose+'.jpg'
 await p.setViewportSize({width:v=='AB'?1520:1100,height:v=='AB'?550:pose=='detail'?620:800})
 let d=await p.evaluate(([v,pose])=>{window.capturePose(v,pose);return [objects.length,ren.info.render.triangles]},[v,pose])
 await p.screenshot({path,quality:v=='AB'?82:94})
 console.log(no,v,pose,...d)
 }
}
}finally{await b.close()}})()
