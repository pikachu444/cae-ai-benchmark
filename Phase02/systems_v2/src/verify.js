const {chromium}=require('/tmp/pwtest/node_modules/playwright')
;(async()=>{const b=await chromium.launch({args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']});let errors=[]
try{const p=await b.newPage({viewport:{width:412,height:860}})
p.on('pageerror',e=>errors.push(e.message));p.on('console',m=>{if(m.type()=='error')errors.push(m.text())})
await p.goto('file://'+process.cwd()+'/review/CAE-09-10.html')
for(let i of [0,1]){
 if(i){await p.locator('nav button').last().click();await p.setViewportSize({width:1220,height:900})}
 await p.waitForFunction(n=>window.ready===n,i,{timeout:30000})
 console.log(await p.evaluate(()=>{const r=[];for(let k of ['R','A','B','AB']){document.querySelector('[data-v='+k+']').click();r.push([mode,ren.info.render.triangles]);if(!ren.info.render.triangles)throw Error('empty')}for(let s of ['detail','apart','cut','home','cover','home'])$(s).click();document.querySelector('details').open=true;const width=document.body.scrollWidth;document.querySelector('details').open=false;return [r,window.innerWidth,width,document.querySelectorAll('tr').length,previews[which].length]}))
}
console.log('errors',errors)
}finally{await b.close()}})()
