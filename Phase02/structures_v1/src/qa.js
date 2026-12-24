const {chromium}=require('/tmp/pwtest/node_modules/playwright')
;(async()=>{let b=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']});let errors=[]
try{
 const p=await b.newPage({viewport:{width:1440,height:960}})
 p.on('pageerror',e=>errors.push(e.message));p.on('console',m=>{if(m.type()=='error')errors.push(m.text())})
 await p.goto('file://'+process.cwd()+'/review/CAE-8.html')
 for(let i of [0,1,2,4,5,6,7,3]){
  if(i)await p.click('nav button:nth-child('+(i+1)+')')
  await p.waitForFunction(n=>window.ready===n,i,{timeout:50000})
  let info=await p.evaluate(()=>{
   if(mode!='AB')document.querySelector('[data-v=AB]').click()
   if(!equal)$('same').click()
   let w=width/2;frame('A',w,height);let a=cam.right;frame('B',w,height);if(a!=cam.right)throw Error('scale')
   $('detail').click();let count=objects.filter(x=>x.visible).length
   if(!count||!ren.info.render.triangles)throw Error('empty detail')
   if(which!=3){$('cut').click();$('sbar').value=-9;$('sbar').dispatchEvent(new Event('input'));$('apart').click()}
   $('home').click();return [model.no,count,mode,document.body.scrollWidth,window.innerWidth,previews[which].length]
  });console.log(info)
  if(i==2)await p.screenshot({path:'work/desk.png'})
  if(i==6){
    await p.setViewportSize({width:390,height:850});await p.click('[data-v=P]');await p.click('#cover');await p.click('#apart')
    console.log('mobile',await p.evaluate(()=>[document.body.scrollWidth,window.innerWidth,objects.filter(x=>x.visible).length]));await p.screenshot({path:'work/phone.png',fullPage:true})
    await p.setViewportSize({width:1440,height:960})
  }
 }
 console.log('ERROR',errors)
}finally{await b.close()}})()
