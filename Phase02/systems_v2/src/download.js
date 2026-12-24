const {chromium}=require('/tmp/pwtest/node_modules/playwright')
;(async()=>{const b=await chromium.launch()
 try {const p=await b.newPage();p.on("pageerror",e=>console.log(e.message.slice(0,80)));await p.goto("https://www.comsol.com/model/vibration-in-a-washing-machine-assembly-19957",{waitUntil:"domcontentloaded",timeout:35000});await p.waitForTimeout(5000);console.log(await p.locator('#downloads').innerText());console.log(await p.locator('#downloads a').evaluateAll(list=>list.map(a=>a.href.slice(0,118))))}finally{await b.close()}})()
