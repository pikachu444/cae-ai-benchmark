from pc_link import *

R = P(__file__).resolve().parents[1]
payload = R / "run/dispatch10"
m = rd(payload / "run.json")
basepc = r"""import zipfile
root=v.parents[1]/'Phase02/geometry_v2/P2_VAL10'
drive,=P('G:/').glob('*/crashtral-study')
packet=drive/'P2_VAL10.zip';manual=drive/'HANDOFF_laptop_P2_VAL10.md'
assert sha(packet)==m['packet'] and sha(manual)==m['request']
assert get(root.parent/'P2_GEO01/live.json')['stage']=='train_FE_complete'
assert not root.exists()
assert get(v/'dyn01/exit.json')['code']==0
print('Drive bytewise confirmation',m['packet'],flush=True)
if consume:
 root.mkdir(parents=True,exist_ok=False)
 with zipfile.ZipFile(packet)as z:
  assert len(z.namelist())==50 and all(P(f).name==f for f in z.namelist())
  z.extractall(root/'source')
 p=root/'source';assert sha(p/'manifest.json')==m['config_sha256']
 task=get(p/'manifest.json');assert sha(p/'pc_val10.py')==task['worker'] and task['commit']==m['commit']
 with (root/'received.json').open('x')as f:json.dump(dict(**m,received=time.time()),f)
 with (root/'console.log').open('xb')as f:
  ans=subprocess.run([sys.executable,'-Bu',str(p/'pc_val10.py')],cwd=root,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=f,stderr=subprocess.STDOUT)
 print('consumer exit',ans.returncode)
"""
if __name__ == "__main__":
    check = "m=" + repr(m) + "\nconsume="
    guard = "import psutil; print(psutil.virtual_memory().available/2**30)"
    while True:
        mem = float(pc(guard))
        print(now(), mem, flush=True)
        if mem >= 3.75:
            break
        if (payload / "STOP").exists():
            raise SystemExit
        time.sleep(180)
    print(pc(check + "False\n" + basepc), flush=True)
    receipt = payload / "relay"
    assert not (receipt / "run.json").exists()
    record(
        receipt,
        dict(
            verified=m,
            program=sha(P(__file__)),
            phase2_commit=commit(R),
            transport="read only G drive handoff, one consumption",
        ),
    )
    print(pc(check + "True\n" + basepc, 259200), flush=True)
