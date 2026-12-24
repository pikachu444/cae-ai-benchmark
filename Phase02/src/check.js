const {chromium}=require(process.env.PLAYWRIGHT_PATH||'playwright'),assert=require('assert');
(async()=>{let browser=await chromium.launch({args:['--enable-unsafe-swiftshader','--use-angle=swiftshader','--disable-dev-shm-usage']});
try{
let p=await browser.newPage({viewport:{width:1340,height:825},acceptDownloads:true}),bad=[];
p.on('pageerror',x=>bad.push(String(x)));p.on('console',x=>{if(x.type()==='error')bad.push(x.text())});
const uri='file://'+process.cwd()+'/review/CAE-02.html';
await p.goto(uri);
async function wait(k){await p.waitForFunction(k=>window.readyModel===k,k,{timeout:75000})}
await wait('05');await p.screenshot({path:'build/ui.png'});
const metrics=async()=>await p.evaluate(()=>[K,objects.filter(o=>o.visible).length,rend.info.render.triangles,rend.info.render.lines,$('stamp').textContent]);
console.log(await metrics());await p.click('#wire');assert((await metrics())[3]>0);
await p.click('#sect');assert((await metrics())[4].includes('절단'));
await p.selectOption('#part','0');assert((await metrics())[1]===1);
await p.click('#only');assert((await metrics())[1]===125);
await p.locator('#nav button').nth(6).click();await wait('07');assert((await metrics())[1]===24);
await p.click('#mirror');assert((await metrics())[1]===3);await p.click('#all');assert((await metrics())[1]===4);
await p.click('#groups input');assert((await metrics())[1]===3);
await p.locator('#nav button').nth(5).click();await wait('ro');await p.locator('#extras button').last().click();await wait('gear');await p.waitForFunction(()=>$('fig').naturalWidth>0);
await p.setViewportSize({width:390,height:844});await p.locator('#nav button').nth(2).click();await wait('03');
await p.screenshot({path:'build/mobile.png',fullPage:true});console.log('mobile width',await p.evaluate(()=>document.documentElement.scrollWidth));
let before=await p.evaluate(()=>angle);await p.mouse.move(156,345);await p.mouse.down();await p.mouse.move(218,370);await p.mouse.up();assert(await p.evaluate(()=>angle)!==before);
let download=p.waitForEvent('download');await p.click('#save');console.log('download',(await download).suggestedFilename());
await p.setViewportSize({width:1340,height:825});await p.locator('#nav button').nth(3).click();await wait('free');assert((await metrics())[1]===610);
await p.click('#all');assert((await metrics())[1]===611);
console.log('errors',bad);assert(!bad.length);
}finally{await browser.close()}})().catch(e=>{console.error(e);process.exit(1)})
