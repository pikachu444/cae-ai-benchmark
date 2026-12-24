const {chromium}=require(process.env.PLAYWRIGHT_PATH||'playwright');
(async()=>{let b=await chromium.launch();try{
const page=await b.newPage({viewport:{width:1440,height:960},deviceScaleFactor:1});
await page.goto('file://'+process.cwd()+'/build/book.html');
await page.evaluate(()=>document.fonts.ready);
console.log(await page.evaluate(()=>[document.images.length,Array.from(document.images).filter(x=>!x.naturalWidth).map(x=>x.src),[...document.querySelectorAll('section')].map(s=>Math.round(s.querySelector('footer').getBoundingClientRect().top-s.querySelector('footer').previousElementSibling.getBoundingClientRect().bottom)),[...document.querySelectorAll('.info,.tile,figcaption,.flex')].filter(x=>x.scrollHeight>x.clientHeight+1||x.scrollWidth>x.clientWidth+2).map(x=>[x.className,x.scrollHeight-x.clientHeight])]));
await page.screenshot({path:'review/overview.png'});
await page.locator('section').nth(3).screenshot({path:'build/sample.png'});
await page.pdf({path:'review/CAE-02.pdf',preferCSSPageSize:true,printBackground:true,outline:true,margin:{top:0,left:0,right:0,bottom:0}})
}finally{await b.close()}})()
