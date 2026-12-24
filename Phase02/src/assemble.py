from catalog import *
import json,base64,pathlib as p,csv,html
P=p.Path
def b64(file):return base64.b64encode(P(file).read_bytes()).decode()
def j(path):return json.loads(P(path).read_bytes())
files={i['file']:i for i in j('raw/sources.json')+[j('raw/'+k+'.json') for k in ['batt','disp','hinge','select_face','select_fixed_constraint_faces']]}
reg('gear','06B','차동기어 하우징','Altair OS-SL-T 1030','gear.zip','Altair · SimLab OS-SL-T 1030',A,'리브로 보강된 캐리어와 커버, 10개 볼트의 조립 예제입니다. 상자형 제품보다 복잡한 형상을 검토할 때 유용합니다.','공식 설명 그림입니다. GDA 파일은 보관했으나 SimLab 전용 형상을 이 환경에서 변환하지 못했습니다. 원 재료는 주철입니다.',[1,1,1],[])
blobs={};prev={'gear':'data:image/png;base64,'+b64('raw/select_fixed_constraint_faces.png')}
with open('review/parts.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['model','name','group','source_id_or_display_order','original_name','type','material_id','element_count','display_triangles','view_min_mm','view_max_mm'])
 for k,d in entries.items():
  r=files[d['file']];d.update(href=r['url'],sha=r['sha256'])
  if k=='gear':
   d['more']='<a target="_blank" href="https://help.altair.com/hwsolvers/os/images/solvers/simlab_frequency_response_analysis_select_face.png">공식 커버 그림 ↗</a>';continue
  if k=='05':d['more']=f'<a target="_blank" href="{R}">Crashtral 논문 I.1 ↗</a><a target="_blank" href="{S}">SHIFT-Crash 100건 ↗</a>접근 조건 동의 필요'
  d['meta']=m=j('build/'+k+'.json')
  blobs[k]=P('build/'+k+'.b64').read_text()
  if P('build/'+k+'-main.jpg').exists():prev[k]='data:image/jpeg;base64,'+b64('build/'+k+'-main.jpg')
  for o in m['parts']:w.writerow([d['num'],d['title'],m['groups'][o['g']],o['id'],o['name'],o['kind'],o.get('material',''),o['n'],o['nf'],o['lo'],o['hi']])
with open('review/sources.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['file','url','size','sha256']);w.writeheader();w.writerows(files.values())
def js(a):return json.dumps(a,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
s=P('src/review.html').read_text()
for k,v in [('LICENSE',P('raw/three.LICENSE').read_text()),('THREE',P('raw/three.js').read_text()),('JS',P('src/viewer.js').read_text()),('CATALOG',js(entries)),('BLOBS',js(blobs)),('PREVIEWS',js(prev))]:s=s.replace('@@'+k+'@@',v)
P('review/CAE-02.html').write_text(s)
