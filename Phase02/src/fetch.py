import requests,concurrent.futures as cf,hashlib,zipfile,time,json,pathlib as pl,os
from urllib.parse import quote
files={'yaris.zip':'https://media.ccsa.gmu.edu/model/2010-toyota-yaris-detailed-v2j.zip','camry.zip':'https://media.ccsa.gmu.edu/model/2012-toyota-camry-detailed-v5a.zip','coarse.zip':'https://media.ccsa.gmu.edu/model/2010-toyota-yaris-coarse-v1l.zip','free.zip':'https://zenodo.org/records/19915213/files/FreeTwinEV_D3.1_CAD_model.zip?download=1','pack.step':'https://raw.githubusercontent.com/openppg/sp140-hardware/main/Openppg%20Electric%20Power%20Pack/V1-V2/Battery.step','ro.step':'https://www.rose-systemtechnik.com/wp-content/rose-import-data/export/STEP/04202807.STEP','gear.zip':'https://help.altair.com/simulation/tutorials/hwsolvers/optistruct/OS-SL-T-1030/Differential_Housing.zip','chip.zip':'https://ansyshelp.ansys.com/public/Views/Secured/Doc_Assets/v261/MAPDL_showcase/td-35.zip','fw.step':'https://raw.githubusercontent.com/FrameworkComputer/Framework-Laptop-13/main/Framework%20Laptop%2013%20CAD.stp','three.js':'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js','three.LICENSE':'https://cdn.jsdelivr.net/npm/three@0.160.0/LICENSE'}
def get(item):
 n,u=item;p=pl.Path('raw')/n
 for i in range(3):
  try:
   if not p.exists():
    r=requests.get(u,timeout=150);r.raise_for_status()
    if n.endswith('step'):assert r.content.startswith(b'ISO')
    if n.endswith('zip'):assert r.content[:2]==b'PK'
    p.write_bytes(r.content)
   h=hashlib.sha256(p.read_bytes()).hexdigest()
   print(n,p.stat().st_size,h,flush=True)
   return dict(file=n,url=u,size=p.stat().st_size,sha256=h)
  except Exception as e:print(n,str(e)[:90],flush=True);time.sleep(3)
if __name__=='__main__':
 with cf.ThreadPoolExecutor(6) as pool:results=list(pool.map(get,files.items()))
 pl.Path('raw/sources.json').write_text(json.dumps(results,indent=2))
