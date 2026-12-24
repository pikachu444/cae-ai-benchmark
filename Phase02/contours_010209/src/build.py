from pathlib import Path as P
import base64,json
base=P(__file__).resolve().parents[1];src=base/'src';raw=base.parent/'raw';work=base/'work'
page=(src/'view.html').read_text()
page=page.replace('/*THREEJS*/','/*\n'+(raw/'three.LICENSE').read_text()+'*/\n'+(raw/'three.js').read_text())
page=page.replace('/*APP*/',(src/'view.js').read_text()+'\n'+(src/'camera.js').read_text())
page=page.replace('/*DATA*/','{'+','.join('"'+p.stem+'":'+p.read_text() for p in sorted(work.glob('*.json'))if p.stem.startswith(('ref','D','P')))+'}')
posters={k:'data:image/jpeg;base64,'+base64.b64encode((work/(k+'-poster.jpg')).read_bytes()).decode() for k in ['01','02','09']if(work/(k+'-poster.jpg')).exists()}
page=page.replace('/*POSTERS*/',json.dumps(posters))
(base/'review'/'CAE-3D.html').write_text(page)

