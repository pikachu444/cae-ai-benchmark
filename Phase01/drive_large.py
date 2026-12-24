from package import *
import time
def remote_items():
 items=json.loads(subprocess.check_output(['rclone','lsjson','--hash','--hash-type','sha256','--drive-root-folder-id',ship,'gdrive:']))
 byname={x['Name']:x for x in items}
 assert len(byname)==len(items)
 return byname
def send(n):
 p=D/'files'/n
 for _ in range(180):
  if p.is_file(): break
  time.sleep(6)
 assert p.is_file()
 if n in remote_items():
  print('already in Drive',n,flush=True)
  return
 print('upload',n,p.stat().st_size,flush=True)
 subprocess.run(['rclone','copyto',str(p),'gdrive:'+n,'--drive-root-folder-id',ship,'--checksum','--immutable','--drive-chunk-size','512M','--retries','3','--retries-sleep','30s','--low-level-retries','10','--stats','45s','--stats-one-line','--stats-log-level','NOTICE','--log-level','NOTICE'],check=True)
 print('uploaded',n,flush=True)
if __name__=='__main__':
 for n in sys.argv[1:]:send(n)
