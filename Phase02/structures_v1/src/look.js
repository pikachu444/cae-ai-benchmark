const {chromium}=require('/tmp/pwtest/node_modules/playwright'), fs=require('fs');
(async()=>{
let b=await chromium.launch({args:['--no-sandbox']});let p=await b.newPage({viewport:{width:1110,height:1600}});
fs.writeFileSync('work/contact.html','<style>body{margin:0}div{display:flex;height:200px;border-bottom:1px solid blue;box-sizing:border-box}img{width:370px;object-fit:contain}</style>'+Array.from({length:8},(_,i)=>'<div>'+['A-main','B-main','B-detail'].map(k=>'<img src="0'+(i+1)+'-'+k+'.jpg">').join('')+'</div>').join(''));await p.goto('file://'+process.cwd()+'/work/contact.html');await p.screenshot({path:'work/contact.png'});await b.close()
})()
