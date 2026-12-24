'use strict';
const $=id=>document.getElementById(id),T=THREE,V=(x=0,y=0,z=0)=>new T.Vector3(x,y,z),cv=$('cv'),area=$('area')
const views={
 '01':{name:'사이드 멤버',cam:[.44,1,.49],parts:['내·외판','격판과 절곡 웹 추가'],common:'레일 내·외판 2,772절점',desc:'레일 앞쪽의 변위를 표시합니다. 뒤쪽 레일과 브래킷은 위치를 보여 주는 원본 부품입니다.'},
 '02':{name:'앞 범퍼',cam:[-1.6,-.74,1.17],parts:['2단 단일 셀 박스','2단 4셀 박스'],common:'범퍼 빔 2,914절점',desc:'원래 범퍼 빔에 시험용 박스 두 개를 연결했습니다. 브래킷과 장착판은 위치를 보여 주는 원본 부품입니다.'},
 '09':{name:'PinePhone',cam:[.22,.48,-1.45],parts:['평행 레일 거치대','사선 지지대 거치대'],common:'뒤판 내면 629점',desc:'네 부싱에 각각 1 N을 가했습니다. 거치대를 숨기면 아래쪽 뒤판의 분포가 보입니다.'}
}
const palette={pcb:0x164e52,steel:0xa4b7c8,mid:0x708aa4,navy:0x264463,ink:0x263e51,cell:0x6cafa8,blue:0x2b659c,chip:0x40628a,copper:0xe57032,brass:0xbd875c,teal:0x0b918d,gold:0xf1ae42,pale:0x8faabb}
const names={krr:'커널 회귀',pod:'POD 연속 예측',ct:'CrashtralLite-S',ts:'Transolver 축소형',mlp:'다층 신경망'}
let K='01',A='B',M='fe',model='krr',j=12,fmt='18',ctx=true,skin=false,whole=false,deform=false,mesh=false
let az=0,el=0,zoom=1,pan=[0,0],ren,world,cam,loaded=false,version=0,ref,sim,refid,simid,objects=[],bbox,baseBox,current=[],limit=1,layout=[],focus=false,selected,failed=false,queued=false
const phone=()=>K=='09',isRaw=()=>M=='orig',isFull=()=>M=='fe'&&whole,unit=()=>phone()?'μm':'mm',tag=()=>phone()?'P'+fmt+A:'D'+K+A+'6'
const format=x=>x.toFixed(phone()&&M=='err'?3:2)
function direction(a){let v=V(...a).normalize();az=Math.atan2(v.y,v.x);el=Math.asin(v.z)}
function home(){direction(views[K].cam);zoom=1;pan=[0,0];focus=false;selected=null}
function show(id,x){$(id).hidden=!x}
function mark(id,on){let o=$(id);o.classList.toggle('active',on);o.setAttribute('aria-pressed',!!on)}
function highlight(id,key,s){for(let b of $(id).children){let on=b.dataset[key]==s;b.classList.toggle('active',on);b.setAttribute('aria-pressed',on)}}
function toolbar(){
 highlight('cases','k',K);highlight('layouts','a',A);highlight('modes','mode',M)
 show('testLabel',phone()&&!isRaw());show('modelLabel',!isRaw()&&M!='fe')
 show('timeline',!isRaw()&&!phone());show('barrow',!isRaw());show('tag2',M=='both')
 show('ctx',!isRaw());show('mesh',!isRaw());show('entire',M=='fe'&&!(K=='01'&&A=='A'))
 show('deform',!isRaw()&&(!phone()||isFull())&&M!='err')
 show('detail',!isRaw());show('skin',K!='02'||isRaw()||ctx&&!deform)
 $('skin').textContent=K=='01'?'레일 외판':K=='02'?'외장 커버':isRaw()?'뒤판':'거치대'
 $('deform').textContent=phone()?'변형 ×50':'변형 ×1'
 $('ctx').textContent='주변 부품'
 for(let [id,x]of Object.entries({ctx,skin,entire:whole,deform,mesh,detail:focus}))mark(id,x)
 $('time').value=j;$('stamp').textContent=(j*.5).toFixed(1)+' ms'
 $('prev').disabled=j==0;$('next').disabled=j==12
 $('detail').textContent=focus?'전체 보기':'결과 확대'
 let v=views[K],sub=phone()?{'18':'패드 간격 106 mm','06':'기준 폭 4.6 mm','02':'두께 2.4 mm'}[fmt]:'9.25 m/s　·　판 두께 ×1.035'
 $('title').textContent=K+'　'+v.name+'　/　'+A+'안 '+(isRaw()?'선정 당시 조립체':v.parts[A=='A'?0:1])
 $('caption').textContent=isRaw()?'예제 선정 당시의 대표 형상입니다. 해석 화면에서 실제 시험 설계의 부품과 비교하세요.':v.desc
 if(!isRaw()&&K=='01'&&!skin)$('caption').textContent+=' 내부가 보이도록 외판을 숨겼습니다.'
 $('what').textContent=isRaw()?'원본과 설계 부품':(isFull()?'전체 해석 표면':v.common)+'　·　'+sub
 $('why').textContent=isRaw()?'이 화면의 색은 부품을 구분합니다. 해석 결과가 아닙니다.':(phone()?(isFull()?'이상화한 뒤판과 거치대의 실제 해석 표면입니다. 내면 629점과 측정 영역이 다릅니다.':'뒤판 내면 변위를 외면의 같은 위치에 투영했습니다. 주변 부품을 끄면 내면 위치에서 확인할 수 있습니다.'):'회색은 현재 결과의 표시 범위 밖입니다. 색은 변위의 크기이며 파란색이 0입니다. 6 ms는 충돌 초기 구간입니다.')
 if(phone()&&!ctx&&!isRaw()&&!isFull())$('why').textContent='내면 629점의 면외 변위를 표시합니다. 거치대는 위치 참고용입니다.'
 if(deform&&!isRaw())$('why').textContent+=' 변형 보기에서는 주변의 미해석 부품을 숨깁니다.'
 let inf=isRaw()?'선정 형상':isFull()?'해석 전체':phone()?'뒤판 내면':K=='01'?'레일 내·외판':'범퍼 빔'
 let text=mode=>mode=='fe'?'유한요소 해석':mode=='pred'?names[model]:mode=='err'?'예측 오차':'선정 형상'
 let title=m=>'<span>'+A+'안　'+text(m)+'</span><small>'+(isRaw()?'형상 검토용':inf+(phone()?' · 4 N':' · '+(j*.5).toFixed(1)+' ms')+(deform?(phone()?' · ×50':' · ×1'):''))+'</small>'
 $('tag1').innerHTML=title(M=='both'?'fe':M);$('tag2').innerHTML=title('pred')
 $('quantity').textContent=(M=='err'?(phone()?'면외 절대 오차':'변위 벡터 오차'):(phone()?'면외 변위 |Uz|':'변위 크기 |U|'))+' ('+unit()+')'
 $('focus').textContent=innerWidth<700?'드래그 · 회전　 두 손가락 · 확대　 탭 · 값':'드래그 · 회전　 휠 · 확대　 클릭 · 값 확인'
}
async function unpack(id){
 const obj=dataset[id],txt=atob(obj.bin),u=new Uint8Array(txt.length)
 for(let i=0;i<u.length;i++)u[i]=txt.charCodeAt(i)
 const stream=new Blob([u]).stream().pipeThrough(new DecompressionStream('deflate')),buf=await new Response(stream).arrayBuffer()
 const get=([start,n],Type=Float32Array)=>new Type(buf,start,n)
 return {...obj,parts:obj.parts.map(p=>({...p,ix:get(p.ix,Uint16Array),xyz:p.xyz?get(p.xyz):null})),xyz:obj.xyz?get(obj.xyz):null,
 fields:obj.fields?Object.fromEntries(Object.entries(obj.fields).map(([k,a])=>[k,get(a)])):null}
}
function fallback(e){
 failed=true;loaded=false;window.ready='fallback';console.error(e)
 show('active',false);show('fallback',true);$('poster').src=posters[K]||'';show('poster',!!posters[K]);toolbar();$('title').textContent=K+'　'+views[K].name+' B안　·　해석 미리보기';$('caption').textContent='';$('what').textContent='';$('why').textContent=''
}
async function change(k,a){
 const id=++version,newK=K!=k;K=k;A=a
 if(newK){model='krr';j=12;M='fe';ctx=true;mesh=false}
 $('model').innerHTML=(phone()?['krr','mlp']:['krr','ct','ts','pod']).map(x=>'<option value="'+x+'">'+names[x]+'</option>').join('')
 $('model').value=model
 if(failed)return fallback('3D unavailable')
 loaded=false;window.ready=false;show('message',true)
 if(newK||!world){skin=phone();whole=false;deform=false;home()}else if(K=='01'&&A=='A')whole=false
 toolbar()
 try{
  let rid='ref'+K,sid=tag()
  let [r,s]=await Promise.all([refid===rid?ref:unpack(rid),simid===sid?sim:unpack(sid)])
  if(id!=version)return
  refid=rid;simid=sid;ref=r;sim=s
  construct();loaded=true;show('message',false);refresh();window.ready=tag()
 }catch(e){fallback(e)}
}
const shader=new T.ShaderMaterial({side:T.DoubleSide,uniforms:{cap:{value:1}},polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1,
 vertexShader:'attribute float val; varying float value; varying vec3 vn; void main(){value=val;vn=normalMatrix*normal;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
 fragmentShader:'uniform float cap;varying float value; varying vec3 vn;vec3 ramp(float s){vec3 c=vec3(24,57,172);c=mix(c,vec3(19,121,218),clamp(s,0.,1.));c=mix(c,vec3(3,185,214),clamp(s-1.,0.,1.));c=mix(c,vec3(11,188,142),clamp(s-2.,0.,1.));c=mix(c,vec3(161,217,81),clamp(s-3.,0.,1.));c=mix(c,vec3(250,220,67),clamp(s-4.,0.,1.));c=mix(c,vec3(251,135,46),clamp(s-5.,0.,1.));c=mix(c,vec3(220,48,36),clamp(s-6.,0.,1.));c=mix(c,vec3(150,19,63),clamp(s-7.,0.,1.));return c/255.;}void main(){vec3 n=normalize(vn)*(gl_FrontFacing?1.:-1.);float shade=.78+.22*max(dot(n,normalize(vec3(-.35,.52,.85))),0.);gl_FragColor=vec4(ramp(8.*value/cap)*shade,1.);}'})
const mats=new Map()
function gray(color,opacity=1){
 let key=color+'-'+opacity
 if(!mats.has(key))mats.set(key,new T.MeshStandardMaterial({color,side:T.DoubleSide,roughness:.66,metalness:.14,polygonOffset:true,polygonOffsetUnits:1,polygonOffsetFactor:1,opacity,transparent:opacity<1,depthWrite:opacity>=1}))
 return mats.get(key)
}
const lineMat=new T.LineBasicMaterial({color:0x15344d,transparent:true,opacity:.43,depthWrite:false})
const gridMat=new T.LineBasicMaterial({color:0x0c2436,transparent:true,opacity:.23,depthWrite:false})
function construct(){
 if(world)world.traverse(o=>o.geometry?.dispose())
 objects=[];selected=null;world=new T.Scene()
 world.add(new T.HemisphereLight(0xffffff,0xd5dcec,1.64))
 let l=new T.DirectionalLight(0xfff8ee,1.36);l.position.set(1.8,2.3,3.4);world.add(l)
 let q=new T.DirectionalLight(0xe8f2ff,.84);q.position.set(-3,-1,-2);world.add(q)
 for(let [type,parts] of [['ref',ref.parts],['sim',sim.parts]])for(let p of parts){
  let g=new T.BufferGeometry(),xyz=p.xyz,ix=p.ix,ids=null
  if(type=='sim'){
   ids=Uint16Array.from(new Set(p.ix));let lookup=new Uint16Array(sim.n)
   ids.forEach((node,i)=>lookup[node]=i)
   ix=Uint16Array.from(p.ix,n=>lookup[n]);xyz=new Float32Array(3*ids.length)
   ids.forEach((node,i)=>xyz.set(sim.xyz.subarray(3*node,3*node+3),i*3))
   g.setAttribute('val',new T.BufferAttribute(new Float32Array(ids.length),1))
  }
  g.setIndex(new T.BufferAttribute(ix,1));g.setAttribute('position',new T.BufferAttribute(xyz.slice(),3))
  g.computeVertexNormals();g.computeBoundingBox()
  let o=new T.Mesh(g,gray(0xa3b5c2));o.frustumCulled=false
  let d=o.userData={...p,type,ids,xyz,outline:null,gray:gray(type=='ref'?0xb1c1cc:0x788fa3),box:g.boundingBox.clone()}
  if(type=='ref'&&p.ix.length<95000||type=='sim'&&p.mode!='plate'){
   let e=new T.LineSegments(new T.EdgesGeometry(g,type=='ref'?32:33),lineMat);d.outline=e;o.add(e)
  }
  if(type=='sim'){
   let w=new T.BufferGeometry();w.setAttribute('position',g.attributes.position)
   const f=new Uint16Array(2*ix.length)
   for(let i=0;i<ix.length;i+=3)f.set([ix[i],ix[i+1],ix[i+1],ix[i+2],ix[i+2],ix[i]],i*2)
   w.setIndex(new T.BufferAttribute(f,1))
   let e=new T.LineSegments(w,gridMat);e.frustumCulled=false;d.grid=e;o.add(e)
  }
  objects.push(o);world.add(o)
 }
 baseBox=new T.Box3()
 for(let o of objects){let d=o.userData;if(d.type=='ref'&&d.group!='result'&&d.stage!='A'&&(phone()||!d.flags||d.flags!='skin'))baseBox.union(d.box)}
}
function visible(d){
 if(d.type=='ref'){
  if(d.stage!='C'&&d.stage!=A)return false
  if(isRaw()){
   if(d.group=='result')return false
   if(d.flags=='skin'||d.flags=='back')return skin
   return true
  }
  if(d.group=='review'||!ctx||deform)return false
  if(d.flags=='skin')return skin
  return true
 }
 if(isRaw())return false
 if(d.flag=='skin'&&!skin)return false
 if(phone()){
  if(d.mode=='plate')return isFull()
  if(d.mode=='mount')return skin&&(!deform||isFull())
  return !isFull()
 }
 return d.mode=='common'||!deform||isFull()
}
function values(m){
 let s=sim,f=s.fields.fea,v=s.fields[model],n=s.n,c=s.c,step=phone()?0:j,full=isFull()
 let num=full?n:c,first=full&&phone()?c:0,
 val=new Float32Array(n),delta=new Float32Array(3*n),top=0,peak=0
 for(let i=first;i<num;i++){
  let a=(n*step+i)*3,b=(step*(v.length/(3*s.t.length))+i)*3,h=3*i
  for(let l=0;l<3;l++)delta[h+l]=m=='fe'?f[a+l]:m=='pred'?v[b+l]:v[b+l]-f[a+l]
  let y=phone()?Math.abs(delta[h+2])*1000:Math.hypot(delta[h],delta[h+1],delta[h+2]);val[i]=y
  if(y>top){top=y;peak=i}
 }
 return {val,delta,top,m,peak}
}
function nice(x){
 if(x<1e-8)return 1
 const t=Math.pow(10,Math.floor(Math.log10(x)))/4
 return Math.ceil(x/t)*t
}
function refresh(){
 if(!loaded)return
 selected=null;toolbar()
 current=isRaw()?[null]:(M=='both'?['fe','pred']:[M]).map(values)
 if(!isRaw()){
  let top=Math.max(...current.map(x=>x.top));limit=nice(top);shader.uniforms.cap.value=limit
  $('ticks').innerHTML=Array.from({length:5},(_,i)=>'<span>'+Number((limit*i/4).toPrecision(4))+'</span>').join('')
  $('max').textContent='최대　'+current.map(x=>format(x.top)).join('  /  ')+' '+unit()
 }
 bbox=new T.Box3()
 for(let o of objects){
  let d=o.userData;o.visible=visible(d)
  if(!o.visible)continue
  if(focus?d.type=='sim'&&(d.mode=='common'||isFull()):true)bbox.union(d.box)
  if(d.type=='ref'){
   o.material=isRaw()?gray(palette[d.col]??0x748998):d.gray
   if(!isRaw()&&d.flags=='back'){o.material=gray(0xa9bdcc);o.material.polygonOffsetUnits=440}
   if(!isRaw()&&d.flags=='skin'&&K=='02')o.material=gray(0xbdcbd6,.12)
   if(!isRaw()&&d.flags=='loose')o.material=gray(0x94a8b8,.22)
  }else{
   d.painted=isFull()||d.mode=='common'
   o.material=d.painted?shader:(phone()?gray(0x455568,.56):d.gray)
   d.grid.visible=mesh&&d.painted
   if(d.outline)d.outline.visible=!deform
   o.position.set(0,0,phone()&&d.mode=='common'&&ctx?-.816:0)
  }
 }
 if(!focus&&ctx&&!deform)bbox.union(baseBox)
 if(bbox.isEmpty())bbox.copy(baseBox)
 draw()
}
function mapField(s){
 if(!s)return
 for(let o of objects){
  let d=o.userData
  if(!o.visible||!d.painted||d.type!='sim')continue
  const g=o.geometry,attr=g.attributes,vals=attr.val.array,x=attr.position.array
  d.ids.forEach((k,i)=>{
   vals[i]=s.val[k]
   for(let j=0;j<3;j++)x[3*i+j]=d.xyz[3*i+j]+(deform?s.delta[3*k+j]*(phone()?50:1):0)
  })
  attr.val.needsUpdate=true;attr.position.needsUpdate=true
  if(deform||d.moved){g.computeVertexNormals();g.computeBoundingSphere();g.computeBoundingBox()}
  d.moved=deform
 }
}

