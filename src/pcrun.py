if __name__ == '__main__':
 from audit_hold import require_release
 require_release()
from pc_link import *
batch=sys.argv[1];x=V/'run'/batch
assert rd(x/'smoke.json')['code']==sha(x/'code.zip')
plan=rd(x/'plan.json')
assert plan['devices']['PC']==['E04:crashtral_s','E04:crashtral_m']
cfg=dict(payload=sha(x/'code.zip'),config_sha=sha(x/'plan.json'),job=batch,commit=plan['commit'])
record(x/'pc',cfg)
print(pc('cfg='+repr(cfg)+'\n'+r"""
p=v/cfg['job'];assert sha(p/'code.zip')==cfg['payload'] and sha(p/'code/plan.json')==cfg['config_sha']
assert not(p/'res').exists() and shutil.disk_usage(v).free>10*2**30
free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']).decode().splitlines()[0])
assert free>3500
with (p/'request.json').open('x')as f: json.dump(cfg,f)
with (p/'console.log').open('xb')as log:
 r=subprocess.run([sys.executable,'-Bu',str(p/'code/fit.py'),str(d/'data'),str(p/'res'),'PC'],stdout=log,stderr=subprocess.STDOUT,cwd=p,env={**os.environ,'OMP_NUM_THREADS':'1','PYTHONNOUSERSITE':'1'})
(p/'exit.json').write_text(json.dumps(dict(code=r.returncode,at=time.time())))
print(r.returncode,(p/'console.log').read_text()[-580:])
""",172800),flush=True)

