from drive_archive import *
import requests,urllib.parse
def run():
 name='05_Dynamic_R17.zip'
 path=D/'files'/name
 size=path.stat().st_size
 if name in remote_items():
  print('already present')
  return
 def auth():
  token=json.loads(subprocess.check_output(['rclone','config','show','gdrive'],text=True,stderr=subprocess.DEVNULL).split('token = ',1)[1].splitlines()[0])['access_token']
  return {'Authorization':'Bearer '+token}
 s=requests.Session()
 s.headers.update(auth())
 base='https://www.googleapis.com/upload/drive/v3/files'
 for attempt in range(6):
  res=s.post(base,params={'uploadType':'resumable','fields':'id,name,size,sha256Checksum,shared'},headers={'X-Upload-Content-Type':'application/zip','X-Upload-Content-Length':str(size)},json={'name':name,'parents':[ship],'mimeType':'application/zip'},timeout=60,allow_redirects=False)
  print('init',res.status_code)
  if res.status_code==200:break
  if res.status_code not in [429,500,502,503,504]:raise RuntimeError('init')
  time.sleep(30*(attempt+1))
 target=res.headers['Location']
 u=urllib.parse.urlsplit(target)
 assert u.scheme=='https' and u.hostname=='www.googleapis.com'
 offset=0
 failures=0
 need_status=False
 chunk=128*1024*1024
 with path.open('rb') as f:
  while failures<9:
   if need_status:
    contents=b''
    hdr='bytes */'+str(size)
   else:
    f.seek(offset)
    contents=f.read(chunk)
    assert contents
    hdr='bytes %d-%d/%d'%(offset,offset+len(contents)-1,size)
   try:
    r=s.put(target,headers={'Content-Type':'application/zip','Content-Range':hdr,'Content-Length':str(len(contents))},data=contents,allow_redirects=False,timeout=(30,180))
    code=r.status_code
   except requests.RequestException:
    code=0
   if code in [200,201]:
    item=r.json()
    assert int(item['size'])==size and item['name']==name
    record=next(x for x in map(json.loads,(D/'hashes.jsonl').read_text().splitlines()) if x['name']==name)
    assert record['sha256']==item['sha256Checksum']
    print('complete SHA256 OK',size)
    return
   if code==308:
    end=int(r.headers.get('Range','bytes=0--1').split('0-')[-1])+1
    if end>offset:failures=0
    elif not need_status:failures+=1
    offset=end
    print(time.strftime('%T'),'position',offset,'of',size,round(offset*100/size,2),'%')
    need_status=False
    continue
   print(time.strftime('%T'),'status',code,'at',offset)
   if code==401:
    remote_items()
    s.headers.update(auth())
   elif code not in [0,403,429,500,502,503,504]:raise RuntimeError('status')
   delay=min(35*(2**failures),240)
   if code==429:delay=max(65,delay)
   if code and r.headers.get('Retry-After','').isdigit():delay=max(delay,int(r.headers['Retry-After']))
   time.sleep(delay)
   failures+=1
   need_status=True
 raise RuntimeError('retries')
try:run()
except Exception as exc:
 print('cannot complete',type(exc).__name__,exc.__traceback__.tb_next.tb_lineno if exc.__traceback__.tb_next else 0)
 sys.exit(1)
