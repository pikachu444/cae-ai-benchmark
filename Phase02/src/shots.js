const {chromium}=require(process.env.PLAYWRIGHT_PATH||'playwright'),fs=require('fs');
(async()=>{
let b=await chromium.launch({args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-dev-shm-usage']});
try{
let page=await b.newPage({viewport:{width:1250,height:820}});
page.on('pageerror',e=>console.log('ERROR',e.message));page.on('console',msg=>{if(msg.type()==='error')console.log(msg.text())});
await page.goto('file://'+process.cwd()+'/review/CAE-02.html?capture');
await page.evaluate(()=>{document.body.className='snap';resize()});
for(let k of process.argv.slice(2)){
 for(let mode of (process.env.POSES||'main,assembly,split,cut,mesh').split(',')){
 let path='build/'+k+'-'+mode+'.jpg';
 if(fs.existsSync(path)&&!process.env.FORCE)continue;
 let meta=await page.evaluate(async([k,m])=>{await pose(k,m);return [window.readyModel,rend.info.render.triangles]},[k,mode]);
 if(meta[0]!==k)throw Error(k);
 await page.screenshot({path,quality:93,timeout:100000});console.log(k,mode,...meta)
 }
}
}finally{await b.close()}
})().catch(e=>{console.error(e);process.exit(1)})
