from context import *
from concurrent.futures import ThreadPoolExecutor
import requests,re,traceback
from kaggle import api
from kaggle.api.kaggle_api_extended import ApiListKernelSessionOutputRequest
batch=sys.argv[1];assert batch in ['dyn01','dyn02']
path=V/'out'/batch/'kaggle'
job=V/'run'/batch;seen=set()
def listing(slug):
 urls={};token=None
 with api.build_kaggle_client()as k:
  while True:
   q=ApiListKernelSessionOutputRequest();q.user_name='pikachu444';q.kernel_slug=slug;q.page_size=20 if not token else 200
   if token:q.page_token=token
   page=k.kernels.kernels_api_client.list_kernel_session_output(q)
   for item in page.files:
    name=item.file_name
    assert name not in urls and re.fullmatch(r'[A-Za-z0-9_.\-/]+',name)and(path/name).resolve().is_relative_to(path)
    urls[name]=item.url
   if not token:first=set(urls)
   token=page.next_page_token
   if not token:break
   assert token not in seen;seen.add(token)
 return urls,first
def fetch(name):
 f=path/name;f.parent.mkdir(exist_ok=True,parents=True)
 if f.exists():return
 for i in range(3):
  try:
   with requests.get(urls[name],headers={'Accept-Encoding':'identity'},timeout=(10,200),stream=True)as r:
    r.raise_for_status()
    tmp=f.with_name(f.name+'.partial')
    with tmp.open('wb')as w:
     for block in r.iter_content(2**18):w.write(block)
    assert tmp.stat().st_size==int(r.headers['Content-Length'])>0
    if not f.exists():os.rename(tmp,f)
    return
  except Exception as ex:print(now(),name,type(ex).__name__,flush=True);time.sleep(4)
 raise RuntimeError(name)
if __name__=='__main__':
 while not (job/'accepted.json').exists():time.sleep(120)
 slug=rd(job/'accepted.json')['slug'].split('/')[1]
 while not path.exists():
  time.sleep(5 if batch=='dyn01'else 120)
 if not (job/'pages/run.json').exists():record(job/'pages',dict(slug=slug,mode='pages after CLI page one'))
 urls,first=listing(slug);print(now(),'total',len(urls),'first page',len(first),flush=True)
 last=[k for k in urls if k.endswith('/exit.json')];assert len(last)==1
 with ThreadPoolExecutor(4)as pool:list(pool.map(fetch,[k for k in urls if k not in first and k not in last]))
 while any(not(path/f).is_file() for f in first):time.sleep(3)
 for k in last:fetch(k)
 dump(job/'pages/sha.json',{k:sha(path/k)for k in urls})
 print(now(),'verified file count',len(urls),flush=True)

