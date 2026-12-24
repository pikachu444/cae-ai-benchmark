const $=id=>document.getElementById(id),T=THREE,cv=$('cv'),V=(a,b,c)=>new T.Vector3(a,b,c),arr=a=>new T.Vector3().fromArray(a),colors={pcb:0x164e52,steel:0xa4b7c8,mid:0x708aa4,navy:0x264463,ink:0x263e51,cell:0x6cafa8,blue:0x2b659c,chip:0x40628a,copper:0xe57032,brass:0xbd875c,teal:0x0b918d,gold:0xf1ae42,pale:0x8faabb}
let equal=false,sharedScale=0,detailActive=false;let mode=innerWidth<650?'B':'AB',which=0,model,world,cam,ren,objects=[],edges=[],seq=0,drag=false,az,el,zoom,pan,apart=false,cover=false,cut=false,materials={},width,height,bounds,manual=null,ray=new T.Raycaster(),pix=1,dirty=false,rendered=false,layer
const plane=new T.Plane(),shadow=new T.Color(0x475965)
const nav=document.querySelector('nav');config.forEach((m,i)=>{let b=document.createElement('button');b.innerHTML='<span>'+m.no+'</span>'+m.short;b.onclick=()=>choose(i);nav.appendChild(b)})
try{ren=new T.WebGLRenderer({canvas:cv,antialias:true,preserveDrawingBuffer:true,alpha:true});ren.autoClear=false;ren.localClippingEnabled=true;ren.setPixelRatio(Math.min(2,devicePixelRatio))}catch(e){}
function fallback(msg){cv.style.display='none';$('fallback').src=previews[which]||'';$('fallback').style.display='block';$('msg').textContent=previews[which]?'':msg;document.querySelector('.tools').style.display='none';$('pick').textContent='정지 화면 · 3D는 최신 브라우저에서 확인';$('ac').style.display='flex';$('bc').style.display='flex'}
function reset(){setcam(model.cam);pan=[0,0];zoom=1;manual=null}
function setcam(a){let p=arr(a).normalize();az=Math.atan2(p.y,p.x);el=Math.asin(p.z)}
function ui(){for(let [i,b] of [...nav.children].entries())b.classList.toggle('on',i==which)
 document.querySelectorAll('[data-v]').forEach(b=>b.classList.toggle('on',mode==b.dataset.v))
 $('same').style.display=mode=='AB'?'':'none'
 $('same').classList.toggle('on',equal);$('detail').classList.toggle('on',detailActive)
 $('ac').style.display=mode.includes('A')?'flex':'none';$('bc').style.display=mode=='A'?'none':'flex';$('stage').className=mode=='AB'?'both':''
 $('bn').textContent=mode=='P'?model.no=='07'?'다이·접속부·열확산 부품 전체':'신규 설계 부품만 표시':model.b
 if(detailActive)$('bn').textContent=model.caption.split('　/')[1]||model.caption
 $('fine').textContent=(equal&&mode=='AB'?'A와 B는 동일한 축척입니다.':'각 화면은 개별 배율입니다.')+'　|　STEP '+(which==6?'기준 포함 ':'변경 부품 ')+model.count+'개 솔리드　·　단위 mm　·　구조 성능 미평가'
 $('cover').style.display=model.hidden&&(mode!='P'||which>=6)&&!(mode=='A'&&which>=6)?'':'none';$('cover').textContent=(model.hidden||'외장')+(cover?' 숨김':' 표시')
 $('cover').classList.toggle('on',cover);$('apart').classList.toggle('on',apart);$('apart').disabled=mode=='A';$('cut').classList.toggle('on',cut);$('sbar').className=cut?'show':''; $('pick').textContent=''}
function vis(m,side){
 const o=m.userData
 if (o.detail&&!cover)return false
 if (window.onlyLeft&&!o.name.startsWith('좌'))return false
 if(mode=='P')return o.tag=='CAD'&&o.stage!='A'
 return o.stage=='C'||o.stage==side
}
function locate(){
 bounds={}
 for (let o of objects)o.position.copy(o.userData.loc).addScaledVector(o.userData.delta,apart?1:0)
 for(let side of ['A','B']){
  let box=new T.Box3()
  for (let o of objects)if(vis(o,side))box.union(o.userData.box.clone().translate(o.position))
  if(box.isEmpty())box.setFromCenterAndSize(V(),V(1,1,1))
  bounds[side]=[box.getCenter(V()),box.getSize(V())]
 }
}
function frame(side,w,h,measure=false){
 let [center,size]=bounds[side],dir=V(Math.cos(az)*Math.cos(el),Math.sin(az)*Math.cos(el),Math.sin(el))
 let rt=V().crossVectors(V(0,0,1),dir).normalize(),up=V().crossVectors(dir,rt).normalize()
 let maxx=0,maxy=0
 for(let obj of objects){
  obj.visible=vis(obj,side)
  if(!obj.visible)continue
  let {box}=obj.userData,cen=box.getCenter(V()).add(obj.position).sub(center),d=box.getSize(V()).multiplyScalar(.5)
  let extent=(u)=>Math.abs(u.dot(cen))+Math.abs(d.x*u.x)+Math.abs(d.y*u.y)+Math.abs(d.z*u.z)
  maxx=Math.max(maxx,extent(rt));maxy=Math.max(maxy,extent(up))
 }
 let scale=manual?manual[3]/2:Math.max(maxx,maxy*w/h)*1.045
 if(measure)return scale
 if(equal&&mode=="AB")scale=sharedScale
 if(manual)center=arr(manual)
 let half=scale/zoom,depth=size.length()*6
 let aim=center.clone().addScaledVector(rt,pan[0]*2*half).addScaledVector(up,pan[1]*2*half*h/w)
 cam.position.copy(aim).addScaledVector(dir,depth/2);cam.up.set(0,0,1);cam.lookAt(aim);cam.left=-half;cam.right=half;cam.top=half*h/w;cam.bottom=-cam.top;cam.near=.01;cam.far=depth*1.2;cam.updateProjectionMatrix();cam.updateMatrixWorld()
 plane.setFromNormalAndCoplanarPoint(rt,center.clone().addScaledVector(rt,Number($('sbar').value)*maxx/50))
 ren.clippingPlanes=cut?[plane]:[]
}
function paint(){
 if(!rendered||!ren)return
 let split=mode=='AB';let w=split?width*.5:width
 if(equal&&split)sharedScale=Math.max(frame("A",w,height,true),frame("B",w,height,true))
 ren.setScissorTest(false);ren.clear();ren.setScissorTest(true)
 for(let s of (split?['A','B']:[mode=='A'?'A':'B'])){
  let x=split&&s=='B'?w:0
  frame(s,w,height);ren.setScissor(x,0,w,height);ren.setViewport(x,0,w,height);ren.render(world,cam)
 }
 ren.setScissorTest(false)
}
function schedule(){if(dirty)return;dirty=true;requestAnimationFrame(()=>{dirty=false;paint()})}
function resize(){width=$('area').clientWidth;height=$('area').clientHeight;if(ren){ren.setSize(width,height,false);schedule()}}
function refresh(){ui();locate();paint()}
function dispose(){
 const dispose=new Set();world?.traverse(o=>{if(o.geometry)dispose.add(o.geometry);if(o.material)dispose.add(o.material)})
 for(let o of dispose)o.dispose()
 materials={};objects=[];edges=[]
}
async function choose(i){
 if(detailActive)mode=innerWidth<650?'B':'AB'
 window.onlyLeft=detailActive=false
 rendered=false;window.ready=-1;let id=++seq;which=i;model=config[i];let m=model
 for(let k of ['body','test','note'])$(k).textContent=m[k]
 $('vars').textContent='조절할 치수　'+m.vars;$('title').textContent=m.no+'　'+m.theme
 $('source').textContent=m.src+'　↗';$('source').href=m.url;$('an').textContent=m.a
 $('fine').textContent='A와 B는 각각 화면에 맞춘 배율입니다.　|　STEP 솔리드 '+m.count+'개　·　단위 mm　·　구조 성능 미평가'
 $('msg').textContent='형상을 불러오는 중…';cover=cut=apart=false;$('sbar').value=0;reset();ui()
 if(!ren||!window.DecompressionStream)return fallback('WebGL과 압축 해제를 지원하는 브라우저가 필요합니다.')
 dispose()
 try{
  let table=scenes[i],s=atob(table.bin),u=new Uint8Array(s.length)
  for(let k=0;k<s.length;k++)u[k]=s.charCodeAt(k)
  const buf=await new Response(new Blob([u]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer()
  if(id!==seq)return
  world=new T.Scene();cam=new T.OrthographicCamera()
  const key=new T.DirectionalLight(0xfff5e3,1.94);key.position.set(4,-5,8)
  const fill=new T.DirectionalLight(0xcedeef,1.3);fill.position.set(-3,6,2)
  const rim=new T.DirectionalLight(0xffffff,.64);rim.position.set(-5,-3,-4)
  world.add(key,fill,rim,new T.HemisphereLight(0xfffffe,0xc6dae2,1.46))
  let geos=new Map,ln=new T.LineBasicMaterial({color:0x143344,transparent:true,opacity:.34})
  for(let [stage,name,col,shift,detail,base,dims,n,m,off,tag] of table.list){
   const k=off+'#'+dims.map(v=>v.toFixed(4)).join('x')
   let geo=geos.get(k)
   if (!geo){
    geo=new T.BufferGeometry()
    let v=new Uint16Array(buf,off,n*3),pt=new Float32Array(n*3)
    for(let j=0;j<pt.length;j++)pt[j]=dims[j%3]*v[j]/65535
    geo.setAttribute('position',new T.BufferAttribute(pt,3));let ind=n<65536?Uint16Array:Uint32Array
    geo.setIndex(new T.BufferAttribute(new ind(buf,off+Math.ceil(n*6/4)*4,m*3),1))
    geo.computeVertexNormals();geo.computeBoundingBox();geos.set(k,geo)
   }
   if(!materials[col])materials[col]=new T.MeshStandardMaterial({color:colors[col],metalness:.16,roughness:.56,side:T.DoubleSide,polygonOffset:true,polygonOffsetUnits:1,polygonOffsetFactor:1})
   let mesh=new T.Mesh(geo,materials[col]),loc=arr(base)
   if(tag.startsWith('module'))loc.x+=Number(tag.slice(6))
   mesh.userData={stage,loc,name,detail,tag,delta:arr(shift),box:geo.boundingBox}
   if(which==6){let d=mesh.userData.delta
    if(name.startsWith('기판 휨'))d.z=16
    else if(name=='공통 열확산 덮개'||name=='방열 핀')d.z=25
    else if(name=='상부 열전달층')d.z=11
    else if(name=='추가 메모리 다이'||name=='메모리 적층 접합부')d.z*=1.65}
   if(which==7){let d=mesh.userData.delta;d.z*=1.8}
   if(which==0&&name.includes('접합 띠'))mesh.userData.delta.z=-48
   if(which==1){let d=mesh.userData.delta;d.x=name.includes('차체')?-65:name.includes('빔 연결판')?68:name.includes('전방')?34:name.includes('후방')?-34:0;d.y=0;d.z=0}
   if(tag=='CAD'||tag=='GDA'||tag=='FE'&&m<8000||tag=='display'&&m<30000){
    if(!geo.edge)geo.edge=new T.EdgesGeometry(geo,tag=='CAD'?24:37)
    mesh.add(new T.LineSegments(geo.edge,ln))
   }
   objects.push(mesh);world.add(mesh)
  }
  $('msg').textContent='';rendered=true;resize();refresh();window.ready=i
 }catch(e){console.error(e);fallback('이 브라우저에서 3D를 열 수 없습니다.')}
}
for(let b of document.querySelectorAll('[data-v]'))b.onclick=()=>{mode=b.dataset.v;window.onlyLeft=detailActive=apart=cut=cover=false;reset();refresh()}
$('cover').onclick=()=>{cover=!cover;refresh()};$('apart').onclick=()=>{apart=!apart;refresh()}
$('cut').onclick=()=>{cut=!cut;refresh()};$('sbar').oninput=schedule
$('same').onclick=()=>{equal=!equal;refresh()}
$('detail').onclick=()=>{
 if(detailActive)return $('home').click()
 detailActive=true;reset();setcam(model.detcam);manual=model.zoom||null
 mode=[0,1,3,5].includes(which)?'P':'B'
 window.onlyLeft=which==1;apart=[0,1,5,6,7].includes(which);cover=which>=6;cut=false
 refresh()
}
$('home').onclick=()=>{if(detailActive)mode=innerWidth<650?'B':'AB';window.onlyLeft=detailActive=cover=apart=cut=false;$('sbar').value=0;reset();refresh()}
let fingers=new Map,start=null,pinch=0
function distance(){const [a,b]=Array.from(fingers.values());return Math.hypot(a.x-b.x,a.y-b.y)}
cv.onpointerdown=e=>{cv.setPointerCapture(e.pointerId);fingers.set(e.pointerId,{x:e.clientX,y:e.clientY});start=[e.clientX,e.clientY];if(fingers.size==2)pinch=distance()}
cv.onpointermove=e=>{
 let f=fingers.get(e.pointerId);if(!f)return
 let dx=e.clientX-f.x,dy=e.clientY-f.y;f.x=e.clientX;f.y=e.clientY
 if(fingers.size==2){let n=distance();zoom=Math.max(.3,Math.min(9,zoom*n/Math.max(1,pinch)));pinch=n}
 else if(e.buttons==2||e.shiftKey){pan[0]-=dx/width*(mode=='AB'?2:1);pan[1]+=dy/height}
 else{az-=dx*.009;el=Math.min(1.56,Math.max(-1.56,el+dy*.009))}
 schedule()
}
cv.onpointerup=e=>{
 if(start&&Math.hypot(e.clientX-start[0],e.clientY-start[1])<5&&fingers.size==1){
 const b=cv.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top,w=mode=='AB'?width*.5:width
 let side=mode=='A'||(mode=='AB'&&x<w)?'A':'B';frame(side,w,height);ray.setFromCamera({x:2*(x%w)/w-1,y:1-y*2/height},cam)
 let p=ray.intersectObjects(objects.filter(o=>o.visible),false).find(h=>!cut||plane.distanceToPoint(h.point)>=0)
 $('pick').textContent=p?side+'  /  '+p.object.userData.name:''
 }
 fingers.delete(e.pointerId)
}
cv.onpointercancel=e=>fingers.delete(e.pointerId)
cv.oncontextmenu=e=>e.preventDefault();cv.onwheel=e=>{e.preventDefault();zoom=Math.max(.32,Math.min(10,zoom*Math.exp(-.0013*e.deltaY)));schedule()}
window.addEventListener('resize',resize)
window.capturePose=(v,pose)=>{document.body.classList.add('photo');mode=v;reset();apart=pose=='separate';cover=pose=='full';cut=false
 if(pose=='detail'||pose=='separate'){setcam(model.detcam);manual=model.zoom||null}
 if(pose=='detail'&&[0,1,3,5].includes(which)){mode='P';apart=which!=3}
 window.onlyLeft=pose=='detail'&&which==1
 if(pose=='detail'&&which>=6){apart=true;cover=true}
 resize();refresh()
}
choose(0)
