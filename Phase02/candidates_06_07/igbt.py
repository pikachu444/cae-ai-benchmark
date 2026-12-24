from pathlib import Path
import requests,concurrent.futures,re
def grab(arg):
 name,u=arg
 r=requests.get(u,timeout=30)
 print(name,r.status_code,len(r.content))
 Path('raw/'+name).write_bytes(r.content)
 if name.endswith('html'):
  for x in r.text.splitlines():
   if any(a in x.lower() for a in ['.png','.mph','download files','model/download','model/image']):print(x.strip()[:190])
with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(grab,[('hast.html','https://www.comsol.com/model/stress-analysis-of-an-igbt-module-under-the-highly-accelerated-stress-test-hast-condition-124191'),('igbt.html','https://www.comsol.com/model/thermal-analysis-of-a-high-power-igbt-module-121521'),('igbt.pdf','https://www.comsol.com/model/download/1497891/models.acdc.igbt_joule_heating.pdf')]))
