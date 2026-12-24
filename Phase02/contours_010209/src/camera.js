let prevsize=''
function fit(w,h){
 let dir=V(Math.cos(az)*Math.cos(el),Math.sin(az)*Math.cos(el),Math.sin(el)),rt=V(0,0,1).cross(dir).normalize(),up=dir.clone().cross(rt)
 let mn=[Infinity,Infinity],mx=[-Infinity,-Infinity]
 for(let o of objects){
  let d=o.userData
  if(focus?(!o.visible||d.type!='sim'||!isFull()&&d.mode!='common'):!o.visible&&!(ctx&&!deform&&d.type=='ref'&&d.group!='result'&&d.stage!='A'&&d.flags!='skin'))continue
  let box=d.box,a=box.getCenter(V()),s=box.getSize(V()).multiplyScalar(.5)
  for(let [i,u]of [rt,up].entries()){
   let center=a.dot(u),ext=Math.abs(u.x)*s.x+Math.abs(u.y)*s.y+Math.abs(u.z)*s.z
   mn[i]=Math.min(mn[i],center-ext);mx[i]=Math.max(mx[i],center+ext)
  }
 }
 let wide=mx[0]-mn[0],high=mx[1]-mn[1],height=Math.max(high*h/Math.max(h-(document.body.classList.contains('photo')?5:Math.min(90,h*.20)),1),wide*h/w*1.08)/zoom
 let size=bbox.getSize(V()).length(),aim=V().addScaledVector(rt,(mx[0]+mn[0])/2+pan[0]*height).addScaledVector(up,(mx[1]+mn[1])/2+pan[1]*height).addScaledVector(dir,bbox.getCenter(V()).dot(dir))
 cam.position.copy(aim).addScaledVector(dir,size*4);cam.up.set(0,0,1);cam.lookAt(aim)
 cam.left=-height*w/h*.5;cam.right=-cam.left;cam.top=height*.5;cam.bottom=-cam.top;cam.near=.001;cam.far=size*10;cam.updateProjectionMatrix();cam.updateMatrixWorld()
}
function axes(){
 let a=$('tri').getContext('2d');a.clearRect(0,0,164,164);a.lineWidth=4;a.lineCap='round';a.textAlign='center';a.textBaseline='middle';a.font='bold 24px sans-serif'
 let v=[V(1),V(0,1),V(0,0,1)].map(u=>u.applyQuaternion(cam.quaternion.clone().invert()))
 for(let i of [0,1,2].sort((p,q)=>v[p].z-v[q].z)){
  let {x,y}=v[i];a.fillStyle=a.strokeStyle=['#c55232','#008776','#286dbc'][i];a.beginPath();a.moveTo(82,82);a.lineTo(82+x*46,82-y*46);a.stroke();a.fillText('XYZ'[i],82+62*x,82-62*y)
 }
}
function draw(){
 if(!loaded)return
 const vert=M=='both'&&area.clientWidth<750&&!phone();area.classList.toggle('vertical',vert);area.classList.toggle('split',M=='both')
 let W=area.clientWidth,H=area.clientHeight,v=[W,H].join('_')
 if(v!=prevsize){ren.setSize(W,H,false);prevsize=v}
 let w=M=='both'&&!vert?W/2:W,h=vert?H/2:H
 fit(w,h);axes();layout=[]
 ren.setScissorTest(false);ren.clear();ren.setScissorTest(true)
 for(let [i,s]of current.entries()){
  let x=vert?0:i*w,y=vert?i*h:0;layout.push({x,y,w,h,s})
  mapField(s);ren.setViewport(x,H-h-y,w,h);ren.setScissor(x,H-h-y,w,h);ren.render(world,cam)
 }
 ren.setScissorTest(false);show('note',!!selected);show('dot',!!selected)
 if(selected){
  let {pt,idx,txt}=selected,c=pt.clone().project(cam),vp=layout[idx]
  $('note').textContent=txt;$('dot').style.left=(vp.x+(c.x+1)*.5*w)+'px';$('dot').style.top=(vp.y+(1-c.y)*.5*h)+'px'
 }
}
function schedule(){if(queued)return;queued=true;requestAnimationFrame(()=>{queued=false;draw()})}
function inspect(e){
 let b=cv.getBoundingClientRect(),x=e.clientX-b.left,y=e.clientY-b.top,idx=layout.findIndex(r=>x>=r.x&&x<r.x+r.w&&y>=r.y&&y<r.y+r.h)
 if(idx<0)return
 let vp=layout[idx];mapField(vp.s);let ray=new T.Raycaster()
 ray.setFromCamera({x:2*(x-vp.x)/vp.w-1,y:1-2*(y-vp.y)/vp.h},cam)
 let res=ray.intersectObjects(objects.filter(o=>o.visible),false),hit=res.find(p=>p.object.material.opacity>.7)||res[0];selected=null
 if(hit){
  let o=hit.object,d=o.userData,pt=hit.point,txt=d.name
  if(d.type=='sim'&&d.painted){
   let inds=[hit.face.a,hit.face.b,hit.face.c],v=i=>V().fromBufferAttribute(o.geometry.attributes.position,i).add(o.position)
   let id=inds.sort((a,b)=>v(a).distanceToSquared(pt)-v(b).distanceToSquared(pt))[0]
   pt=v(id);let key=d.ids[id];txt+='　'+(phone()&&key<629?'격자 ':'절점 ')+(key+1-(phone()&&key>=629?629:0))+'　'+format(vp.s.val[key])+' '+unit()
  }else if(!isRaw())txt+=' · 표시 영역 밖'
  selected={pt,idx,txt}
 }
 draw()
}
let fingers=new Map(),down,travel=0
function pinch(){
 const [a,b]=Array.from(fingers.values())
 return {dist:Math.hypot(a.x-b.x,a.y-b.y),x:(a.x+b.x)*.5,y:(a.y+b.y)*.5}
}
function drag(dx,dy){let h=layout[0].h;pan[0]-=dx/h;pan[1]+=dy/h}
function scale(v){zoom=Math.min(18,Math.max(.3,zoom*v))}
cv.onpointerdown=e=>{
 if(!loaded)return
 cv.setPointerCapture(e.pointerId);fingers.set(e.pointerId,{x:e.clientX,y:e.clientY});travel=fingers.size==1?0:10;down=e.button
}
cv.onpointermove=e=>{
 let p=fingers.get(e.pointerId);if(!p||!loaded)return
 let t=fingers.size==2?pinch():null,dx=e.clientX-p.x,dy=e.clientY-p.y
 travel+=Math.hypot(dx,dy);p.x=e.clientX;p.y=e.clientY
 if(t){let u=pinch();scale(u.dist/Math.max(t.dist,1));drag(u.x-t.x,u.y-t.y)}
 else if(down==2||e.shiftKey)drag(dx,dy)
 else{az-=dx*.009;el=Math.max(-1.565,Math.min(1.565,el+dy*.009))}
 if(travel>4)selected=null;schedule()
}
cv.onpointerup=e=>{if(loaded&&travel<5&&fingers.size==1&&down==0)inspect(e);fingers.delete(e.pointerId)}
cv.onpointercancel=e=>fingers.delete(e.pointerId)
cv.oncontextmenu=e=>e.preventDefault()
cv.onwheel=e=>{e.preventDefault();selected=null;scale(Math.exp(-.0014*e.deltaY));schedule()}
function mode(m){
 if(M=='orig'&&phone())skin=true
 M=m;whole=deform=false
 if(isRaw()){focus=false;ctx=true}
 refresh()
}
function tick(n){j=Math.min(12,Math.max(0,n));refresh()}
for(let b of $('cases').children)b.onclick=()=>change(b.dataset.k,A)
for(let b of $('layouts').children)b.onclick=()=>change(K,b.dataset.a)
for(let b of $('modes').children)b.onclick=()=>mode(b.dataset.mode)
$('model').onchange=e=>{model=e.target.value;refresh()}
$('test').onchange=e=>{fmt=e.target.value;change(K,A)}
$('mesh').onclick=()=>{mesh=!mesh;refresh()}
$('skin').onclick=()=>{skin=!skin;refresh()}
$('ctx').onclick=()=>{ctx=!ctx;if(ctx)deform=false;refresh()}
$('entire').onclick=()=>{whole=!whole;if(phone())skin=true;deform=false;refresh()}
$('deform').onclick=()=>{deform=!deform;if(deform){ctx=false;focus=true;pan=[0,0];zoom=1}else{ctx=true;focus=false}refresh()}
$('time').oninput=e=>tick(+e.target.value)
$('next').onclick=()=>tick(j+1)
$('prev').onclick=()=>tick(j-1)
$('detail').onclick=()=>{focus=!focus;pan=[0,0];zoom=1;refresh()}
$('home').onclick=()=>{home();refresh()}
window.addEventListener('resize',()=>{if(loaded){toolbar();schedule()}})
window.capture=async(k='01',m='fe',a='B',alg='krr',full=false,photo=true)=>{
 document.body.classList.toggle('photo',photo);await change(k,a);model=alg;$('model').value=model
 M=m;skin=phone();whole=full;mesh=deform=false;ctx=true;home();j=12;refresh()
}
try{
 ren=new T.WebGLRenderer({canvas:cv,antialias:true,alpha:true,preserveDrawingBuffer:true})
 ren.autoClear=false;ren.setPixelRatio(Math.min(2,window.devicePixelRatio||1))
 cam=new T.OrthographicCamera(-1,1,1,-1,.01,10000)
 if(!window.DecompressionStream)throw Error('DecompressionStream')
 change('01','B')
}catch(e){fallback(e)}

