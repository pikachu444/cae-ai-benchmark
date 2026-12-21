import csv,json,datetime as dt,os,hashlib,subprocess,sys,platform,time
from pathlib import Path as P
V=P(__file__).resolve().parents[1]
C=P.home()/'projects/crashtral'
H=P(os.getenv('HIDENN_DATA',C.parent/'hidenn-study'))
COMP=C/'comparison'
REP=COMP/'reports'
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(path):
 with P(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rd(f):return json.loads(P(f).read_bytes())
def rows(f):return list(csv.DictReader(P(f).open(encoding='utf-8-sig')))
def dump(p,data):
 p=P(p);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.partial')
 t.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1,default=str));os.replace(t,p)
def table(p,r):
 p=P(p);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.partial')
 with t.open('w')as f:
  w=csv.DictWriter(f,fieldnames=dict.fromkeys(k for a in r for k in a));w.writeheader();w.writerows(r)
 os.replace(t,p)
def commit(d=V):return subprocess.check_output(['git','-C',str(d),'rev-parse','HEAD'],text=True).strip()
def record(p,cfg):
 from model_deps import revisions
 models=revisions()
 p=P(p);p.mkdir(exist_ok=True,parents=True)
 args=dict(config=cfg,code=commit(),source=sha(sys.argv[0]),base=commit(C/'crashbench'),hidenn=models["hidenn-ai"],crashtral=models["crashtral"],start=now(),python=platform.python_version(),platform=platform.platform())
 args['config_sha256']=hashlib.sha256(json.dumps(cfg,sort_keys=True,default=str).encode()).hexdigest()
 with (p/'run.json').open('x')as f:json.dump(args,f,default=str,indent=2)
 return args
def source(row):
 q=C/row['source']
 return q if q.exists() else COMP/'work/laptop'/row['source'].split(chr(92))[-1]

