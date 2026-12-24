const {chromium}=require('/tmp/pwtest/node_modules/playwright')
;(async()=>{let b=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']});try{
 let p=await b.newPage({viewport:{width:840,height:852}})
 p.on('pageerror',e=>console.log(e))
 await p.goto('file://'+process.cwd()+'/work/options/more.html')
 for(let i of [0,1,2]){
  if(i)await p.evaluate(i=>choose(i),i)
  await p.waitForFunction(i=>window.ready===i,i)
  for(let v of ['A','B']){
    const d=await p.evaluate(v=>{if(v=='B'&&which<2)for(let o of objects)o.userData.delta.z*=which==1?2.5:1.45;capturePose(v,v=='A'?'main':'separate');return model.no},v)
    await p.screenshot({path:'work/options/'+d+v+'.jpg',quality:94});console.log(i,v,d)
  }
 }
}finally{await b.close()}})()
