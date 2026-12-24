const $=id=>document.getElementById(id),V=THREE.Vector3,T=THREE,fmt=n=>Number(n).toLocaleString('en-US'),vec=a=>new V(...a);
const palette=['#3976a4','#18a490','#eb8639','#455974','#9578bb','#c45565','#90b2c8','#b7a06c','#728c96'];
const navs=[['01','레일'],['02','범퍼'],['03','도어'],['free','배터리'],['05','전방 차체'],['ro','하우징'],['07','플립칩'],['fw','노트북']];
const extra={free:['free','pack'],ro:['ro','gear'],fw:['fw','batt','disp','hinge']};
let world=new T.Scene(),cam=new T.OrthographicCamera(-1,1,1,-1,.01,15),rend,model,K,M,D,B,mid,span,angle,el,scale,pan,objects=[],groups,section,explode,mesh,mirror,pick,token=0,width,height;
let plane=new T.Plane(),light=new T.DirectionalLight(0xfff6eb,2.04),fill=new T.DirectionalLight(0xd9edff,1.1);
world.add(new T.HemisphereLight(0xffffff,0xb7c6d9,1.65),light,fill);
try{rend=new T.WebGLRenderer({canvas:$('c'),alpha:true,antialias:true,preserveDrawingBuffer:true});rend.localClippingEnabled=true;rend.setPixelRatio(Math.min(devicePixelRatio,1.7))}catch(e){console.warn(e)}
const rootKey=k=>navs.find(([x])=>x===k||extra[x]?.includes(k))[0];
for(const [i,[x,l]] of navs.entries()){
 let b=document.createElement('button');b.innerHTML='<b>0'+(i+1)+'</b>'+l;b.onclick=()=>load(x);$('nav').append(b)
}
function ui(){
 let a=rootKey(K);[...$('nav').children].forEach((b,i)=>{b.classList.toggle('on',navs[i][0]===a);if(b.classList.contains('on')&&!document.body.classList.contains('snap'))b.scrollIntoView({block:'nearest',inline:'nearest'})});
 $('extras').replaceChildren();for(let k of extra[a]||[]){let b=document.createElement('button');b.textContent=({free:'FreeTwinEV',pack:'OpenPPG',fw:'전체',batt:'배터리',disp:'화면',hinge:'힌지',ro:'ROSE',gear:'Altair 참고'})[k];b.classList.toggle('on',k===K);b.onclick=()=>load(k);$('extras').append(b)}
 $('tag').textContent='MODEL '+D.num+'   /   '+(K==='gear'?'REFERENCE':M.nodes?'FE  ·  '+(K==='07'?'CDB':'KEY'):'CAD  ·  STEP');$('title').textContent=D.title;
 $('desc').textContent=D.aim;$('scope').textContent=D.limit;$('source').innerHTML='<b>'+D.source+'</b><div><a href="'+D.url+'" target="_blank" rel="noopener">출처 ↗</a><a target="_blank" rel="noopener" href="'+D.href+'">원본 파일 ↗</a></div>'+(D.more||'')+'<div>SHA-256　'+D.sha.slice(0,16)+'…</div>';
 $('part').replaceChildren(new Option('개별 부품 선택 · 전체 목록','-1'));$('groups').replaceChildren();
 $('metrics').innerHTML=(K==='gear'?[['원본 형식','GDA'],['형상 확인','공식 그림']]:M.nodes?[['원본 절점',fmt(M.nodes)],['원본 요소',fmt(M.elements)],[K==='07'?'재료 영역':'선택 파트',fmt(M.parts.length)],['재료 ID',fmt(M.materials)]]:[['표시 형상',fmt(M.parts.length)],['표시 삼각형',fmt(M.triangles)]]).map(([l,v])=>'<div><small>'+l+'</small><strong>'+v+'</strong></div>').join('');
 let ok=rend&&K!=='gear';
 $('part').hidden=$('only').hidden=$('groupTitle').hidden=!ok;$('tools').style.display=ok?'flex':'none';$('guide').style.display=ok?'':'none';$('fig').hidden=!!ok;$('c').hidden=!ok;
 $('notice').textContent='';$('stamp').textContent='';$('dims').textContent='';$('viewnote').textContent='';
 if(!ok){$('fig').src=previews[K]||'';$('stamp').textContent=K==='gear'?'Altair 공식 튜토리얼 · 참고 이미지':'WebGL 없음 · 정지 화면';return}
 $('dims').textContent='외곽 크기　'+M.high.map((x,i)=>(x-M.low[i]).toFixed(K==='07'?3:1)).join(' × ')+' mm'+(K==='07'?' (1/8)':'');
 $('viewnote').textContent=(K==='07'?'전체 원본 중 입체 요소 11,558개를 표시합니다.':M.nodes?'원본 중 선택한 셸·솔리드 기준입니다. 재료 ID 수는 재질 종류와 다릅니다. 연결용 빔과 접촉 카드는 표시에서 제외했습니다.':'표시 형상은 조립 위치별로 읽은 형상 개수입니다. CAD 삼각형은 화면 표시용이며 해석 요소가 아닙니다.')+' 색상은 부품군을 나타냅니다. 분해 간격은 설명용입니다.';
 $('wire').textContent=M.nodes?'FE 요소선':'삼각망';$('mirror').hidden=$('bump').hidden=K!=='07';
 for(const [i,g] of M.groups.entries()){
  let label=document.createElement('label'),box=document.createElement('input');box.type='checkbox';box.checked=true;
  label.append(box);let sw=document.createElement('i');sw.style.background=palette[D.colors[i]];label.append(sw,document.createTextNode(g));let n=document.createElement('small');n.textContent=M.parts.filter(p=>p.g===i).length;label.append(n);$('groups').append(label);
  box.onchange=()=>{pick=-1;groups[i]=box.checked;update(true)}
 }
 M.parts.forEach((p,i)=>$('part').add(new Option(p.id+' · '+p.name.split('/').pop(),i)))
}
function cleanup(){
 for(const o of objects){world.remove(o);o.geometry.dispose();o.material.dispose();if(o.edge){o.edge.geometry.dispose();o.edge.material.dispose()}}objects=[];
}
async function load(k){
 let t=++token;window.readyModel=null;cleanup();K=k;D=catalog[k];M=D.meta||{};ui();$('wait').hidden=true;
 if(!rend||K==='gear'){window.readyModel=K;return}
 $('wait').hidden=false;
 try{
 let z=atob(blobs[k]),arr=new Uint8Array(z.length);for(let i=0;i<z.length;i++)arr[i]=z.charCodeAt(i);
 const stream=new Blob([arr]).stream().pipeThrough(new DecompressionStream('deflate'));
 let buf=await new Response(stream).arrayBuffer();if(t!==token)return;
 B=buf;mid=vec(M.high).add(vec(M.low)).multiplyScalar(.5);span=vec(M.high).sub(vec(M.low)).length();
 for(let [i,p] of M.parts.entries()){
  let g=new T.BufferGeometry(),a=new Uint16Array(buf,p.offset,p.nv*3),v=new Float32Array(a.length);
  for(let j=0;j<3;j++){let d=(p.hi[j]-p.lo[j])/65535;for(let n=j;n<v.length;n+=3)v[n]=p.lo[j]+d*a[n]}
  g.setAttribute('position',new T.BufferAttribute(v,3));let C=p.nv<65536?Uint16Array:Uint32Array,off=p.offset+Math.ceil(a.byteLength/4)*4,ids=new C(buf,off,p.nf*3);g.setIndex(new T.BufferAttribute(ids,1));
  let mat=new T.MeshStandardMaterial({color:palette[D.colors[p.g]],flatShading:true,side:T.DoubleSide,roughness:.78,metalness:.09});
  let o=new T.Mesh(g,mat);o.p=p;o.pid=i;o.c=vec(p.hi).add(vec(p.lo)).multiplyScalar(.5);o.edges=new C(buf,off+ids.byteLength,p.ne*2);g.computeBoundingBox();world.add(o);objects.push(o);
  if(K==='07')for(let j=1;j<8;j++){
   let l=new T.Mesh(g,mat);l.p=p;l.pid=i;l.c=o.c;l.edges=o.edges;l.rep=j;world.add(l);objects.push(l)
  }
 }
 reset();window.readyModel=K;$('wait').hidden=true;
 }catch(e){console.error(e);$('wait').textContent='이 브라우저에서는 3D 파일을 열지 못했습니다. 최신 Chrome 또는 Edge에서 열어 주세요.'}
}
function aim(dir){
 angle=Math.atan2(dir[1],dir[0]);el=Math.atan2(dir[2],Math.hypot(dir[0],dir[1]))
}
function reset(all=false){
 groups=M.groups.map((g,i)=>all||!D.hidden.includes(i));section=-1;mesh=false;pick=-1;mirror=K==='07'&&!all;
 explode=all?0:D.ex;aim(D.cam);$('cut').value=50;update(true)
}
function direction(){return new V(Math.cos(angle)*Math.cos(el),Math.sin(angle)*Math.cos(el),Math.sin(el))}
function offset(o){
 let i=o.p.g,d=o.c.clone().sub(mid).multiplyScalar(1/span),s=Math.sign(d.z)||1;
 if(K==='07')return new V(0,0,[.06,.25,.14,-.13][i]);
 if(K==='ro')return new V(i===0||i===2?-.52:.06,i===0||i===2?.22:0,[.56,-.1,.32,.03][i]);
 if(K==='fw')return new V(0,0,[-.06,.022,0,.01,-.16,.32,.17,.055][i]);
 if(K==='03')return new V(0,[-.2,.36,.22,.09,0,.04,.14,-.43][i],0);
 if(K==='01')return new V([0,0,0,.16,-.04][i],[-.21,.26,.03,0,.36][i],[0,0,0,0,.06][i]);
 if(K==='02')return new V([.05,-.04,-.22,-.08,.16,.36][i],d.y*.45,0);
 if(K==='free')return new V(d.x*.22,d.y*.22,[0,.18*s,.235*s,.28*s,.57,.32*s,.38*s,-.53][i]);
 if(K==='pack')return new V(d.x*.21,i===5?d.y*.63:d.y*.15,[.24*s,0,.46*s,0,-.71,0,.51*s][i]);
 if(K==='05')return d.multiplyScalar(.77).add(new V(0,0,i===8?.34:i===7?-.23:0));
 if(K==='batt'||K==='disp')return new V(d.x*.25,d.y*.2,[-.14,0,.15,.25][i]);
 return d.multiplyScalar(.96)
}
function update(refit=false){
 $('part').value=pick;$('exp').value=explode*100;$('wire').classList.toggle('on',mesh);$('mirror').classList.toggle('on',mirror);
 $('sect').textContent=section<0?'단면 보기':'단면 '+['X','Y','Z'][section]+' →';$('sect').classList.toggle('on',section>=0);$('slide').style.display=section<0?'none':'flex';
 let center=mirror?new V(0,0,mid.z):mid,unit=span*(mirror?2:1);
 plane.normal.set(0,0,0);if(section>=0)plane.normal.setComponent(section,-1);
 plane.constant=(Number($('cut').value)/100-.5)*1.5;
 rend.clippingPlanes=section>=0?[plane]:[];
 [...$('groups').querySelectorAll('input')].forEach((b,i)=>b.checked=pick<0?groups[i]:M.parts[pick].g===i);
 let visible=0;
 for(let o of objects){
  o.visible=(!o.rep||mirror)&&(pick===-1?groups[o.p.g]:o.pid===pick);if(!o.visible)continue;
  visible++;o.scale.setScalar(1/unit);
  if(o.rep){o.rotation.z=Math.floor(o.rep/2)*Math.PI/2;if(o.rep%2)o.scale.y*=-1}
  o.position.copy(center).multiplyScalar(-1/unit).addScaledVector(offset(o),explode);
  if(mesh&&!o.edge){
   let g=new T.BufferGeometry();g.setAttribute('position',o.geometry.getAttribute('position'));
   if(o.edges.length)g.setIndex(new T.BufferAttribute(o.edges,1));else{
    let a=o.geometry.index.array,b=new Uint32Array(a.length*2);for(let j=0;j<a.length;j+=3){let u=j*2;b[u]=a[j];b[u+1]=b[u+2]=a[j+1];b[u+3]=b[u+4]=a[j+2];b[u+5]=a[j]}
    g.setIndex(new T.BufferAttribute(b,1))
   }
   o.edge=new T.LineSegments(g,new T.LineBasicMaterial({color:0x0a2234,transparent:true,opacity:o.edges.length?.56:.34}));o.add(o.edge)
  }
  if(o.edge)o.edge.visible=mesh;
  o.material.polygonOffset=mesh;o.material.polygonOffsetUnits=1;o.material.polygonOffsetFactor=1;
 }
 $('stamp').textContent=D.desc+(K==='07'?(mirror?'　/　대칭 복제 ×8':'　/　원본 1/8'):'')+(section>=0?'　/　절단면 개방':'');
 $('notice').textContent=!visible?'표시할 부품을 선택하세요':pick>=0?partText(M.parts[pick]):(explode?'분해 간격 '+Math.round(explode*100)+'%　·　':'')+(visible/(mirror?8:1))+' / '+M.parts.length+' 표시';
 if(refit&&visible)fit();else draw()
}
function partText(p){return p.id+'  ·  '+p.name.split('/').pop()+(p.n?'　/　요소 '+fmt(p.n):'')}
function basis(){
 let z=direction(),x=new V(0,0,1).cross(z).normalize(),y=z.clone().cross(x);return [x,y,z]
}
function fit(){
 let [x,y]=basis(),l=Infinity,r=-Infinity,b=Infinity,t=-Infinity;
 for(let o of objects){if(!o.visible)continue;o.updateMatrix();let m=o.matrix.elements,a=o.geometry.attributes.position.array;
 for(let j=0;j<a.length;j+=3){let X=m[0]*a[j]+m[4]*a[j+1]+m[12],Y=m[1]*a[j]+m[5]*a[j+1]+m[13],Z=m[10]*a[j+2]+m[14],h=X*x.x+Y*x.y+Z*x.z,v=X*y.x+Y*y.y+Z*y.z;l=Math.min(l,h);r=Math.max(r,h);b=Math.min(b,v);t=Math.max(t,v)}}
 if(!isFinite(l))return;
 pan=x.multiplyScalar((r+l)/2).addScaledVector(y,(b+t)/2);scale=Math.max((r-l)*height/width,t-b,.0001)*1.2;draw()
}
function draw(){
 if(!rend||!pan)return;let [x,y,z]=basis();
 cam.left=-(cam.right=scale*.5*width/height);cam.bottom=-(cam.top=.5*scale);cam.up.set(0,0,1);cam.position.copy(pan).addScaledVector(z,5);cam.lookAt(pan);cam.updateProjectionMatrix();
 light.position.copy(z).addScaledVector(x,-.64).addScaledVector(y,1.03);fill.position.copy(x).addScaledVector(z,.32).addScaledVector(y,-.36);rend.render(world,cam)
}
function resize(){
 width=$('stage').clientWidth;height=$('stage').clientHeight;rend?.setSize(width,height,false);
 if(objects.length&&pan)fit()
}
new ResizeObserver(resize).observe($('stage'));resize();
$('fit').onclick=fit;$('reset').onclick=()=>reset();$('all').onclick=()=>reset(true);
$('only').onclick=()=>{groups.fill(true);pick=-1;update(true)};
$('wire').onclick=()=>{mesh=!mesh;update()};$('sect').onclick=()=>{section=section===2?-1:section+1;$('cut').value=50;update()};
$('cut').oninput=()=>update();$('exp').oninput=()=>{explode=+$('exp').value/100;update(true)};
$('part').onchange=()=>{pick=+$('part').value;update(true)};
$('mirror').onclick=()=>{mirror=!mirror;update(true)};
function showBump(){
 mirror=true;explode=0;pick=0;section=-1;mesh=true;aim([.51,-1,.54]);update(false);
 pan=new V(3.265,0,.6875-mid.z).multiplyScalar(.5/span);
 scale=.188/(2*span)*Math.max(1,height/width);
 $('notice').textContent='바깥쪽 솔더 범프 1개 확대 · 원본 절반과 대칭상 · 높이 0.075 mm';draw()
}
$('bump').onclick=showBump;
$('save').onclick=()=>{draw();let a=document.createElement('a');a.download='CAE-'+D.num+'.png';a.href=$('c').toDataURL('image/png');a.click()};
let pts=new Map(),moved=false,start;
let c=$('c');c.oncontextmenu=e=>e.preventDefault();
c.onpointerdown=e=>{c.setPointerCapture(e.pointerId);pts.set(e.pointerId,[e.clientX,e.clientY]);start=[e.clientX,e.clientY];moved=pts.size>1};
function zoom(d){scale=Math.max(.00015,Math.min(8,scale*d));draw()}
c.onwheel=e=>{e.preventDefault();zoom(Math.exp(Math.max(-.4,Math.min(.4,e.deltaY*.0015))))};
c.onpointermove=e=>{
 let p=pts.get(e.pointerId);if(!p)return;let dx=e.clientX-p[0],dy=e.clientY-p[1],prev=[...pts.values()];pts.set(e.pointerId,[e.clientX,e.clientY]);if(Math.hypot(e.clientX-start[0],e.clientY-start[1])>3)moved=true;
 if(pts.size===2){let dist=([a,b])=>Math.max(1,Math.hypot(a[0]-b[0],a[1]-b[1]));zoom(dist(prev)/dist([...pts.values()]));return}
 if(e.buttons===2||e.shiftKey){let [x,y]=basis();pan.addScaledVector(x,-dx*scale/height).addScaledVector(y,dy*scale/height)}
 else{angle-=dx*.008;el=Math.max(-1.565,Math.min(1.565,el+dy*.008))}
 draw()
};
c.onpointercancel=e=>pts.delete(e.pointerId);
c.onpointerup=e=>{
 pts.delete(e.pointerId);if(moved||!objects.length)return;let rect=c.getBoundingClientRect(),r=new T.Raycaster();
 r.setFromCamera(new T.Vector2(2*(e.clientX-rect.left)/width-1,1-2*(e.clientY-rect.top)/height),cam);
 let hit=r.intersectObjects(objects.filter(o=>o.visible),false).find(h=>section<0||plane.distanceToPoint(h.point)>=0);
 if(hit)$('notice').textContent=partText(hit.object.p)
};
window.pose=async(k,mode='main')=>{
 if(K!==k||window.readyModel!==k)await load(k);
 if(!rend||K==='gear')return;
 reset();
 if(mode==='assembly'){reset(true);if(K==='07')mirror=true;if(K==='02')aim([1,-.42,.56])}
 if(mode==='split'){groups.fill(true);if(K==='07')groups[2]=false;if(K==='pack')groups[4]=false;explode=K==='05'?.65:.94;aim(K==='03'?[.91,-.75,.49]:K==='02'?[.64,-.7,.52]:K==='01'?[.65,1,.72]:K==='free'?[.5,-1,.37]:[.5,-1,.48])}
 if(mode==='cut'){explode=0;groups.fill(true);section=['01','03','fw','pack','free','batt','disp','hinge'].includes(k)?0:1;aim(section===0?[1,-.39,.35]:[.31,1,.42]);$('cut').value=50}
 if(mode==='detail'&&K==='07'){showBump();return}
 if(mode==='detail'){
  
  if(K==='ro'){pick=1;explode=0;aim([.1,-1,1.52])}
  if(K==='free'){groups=groups.map((_,i)=>[0,1,7].includes(i));explode=.25}
  if(K==='fw'){groups=groups.map((_,i)=>[0,1,2,3,4].includes(i));explode=0}
  if(K==='03'){groups=groups.map((_,i)=>[2,3,4,5].includes(i));explode=0}
  if(K==='02'){groups=groups.map((_,i)=>[0,1,2,3].includes(i));explode=0;aim([-.6,1,.57])}
  if(K==='05'){groups=groups.map((_,i)=>[0,1,2,7].includes(i));explode=0}
  if(K==='01'){groups=groups.map((_,i)=>[0,2,3].includes(i));aim([.47,1,.75]);explode=.14}
 }
 if(mode==='mesh'){mesh=true;if(K==='07'){mirror=false;explode=.28;groups.fill(true)}if(K==='free')pick=0;if(K==='ro')pick=1;if(K==='fw')pick=85;}
 update(true)
};
if(!location.search.includes('capture'))load(catalog[location.hash.slice(1)]?location.hash.slice(1):'05');
