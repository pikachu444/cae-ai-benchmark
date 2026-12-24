import json,base64,hashlib,csv,os,sys
from pathlib import Path as P
os.chdir(P(__file__).resolve().parents[1])
cfg=json.loads(P('src/cases.json').read_text());scenes=[];pre=[]
for i,d in enumerate(cfg):
 n=d['no']
 j=json.loads(P(f'work/{n}.check.json').read_text())
 r=json.loads(P(f'work/{n}.step.json').read_text())
 c=list(csv.DictReader(open(f'step/{n}.csv',encoding='utf-8-sig')))
 assert len(c)==j['solids']==r['body_count'] and not j['overlap']
 d['count']=len(c)
 scenes.append(P('work/'+n+'.scene').read_text())
 prev=P('work/'+n+'-AB-main.jpg')
 pre.append('data:image/jpeg;base64,'+base64.b64encode(prev.read_bytes()).decode() if prev.exists() else '')
s=P('src/view.html').read_text()
for k,v in [('LICENSE',P('../raw/three.LICENSE').read_text()),('THREE',P('../raw/three.js').read_text()),('CONFIG',json.dumps(cfg,ensure_ascii=False)),('CODE',P('src/view.js').read_text()),('FALLBACK',json.dumps(pre)),('SCENES','['+','.join(scenes)+']')]:s=s.replace('@@'+k+'@@',v)
P('review/CAE-8.html').write_text(s)

