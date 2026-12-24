from start import *
def extend(k,folder,until):
 d=here/folder/k
 assert not d.exists()
 setup=(here/'src/tmax.py').read_text()
 if folder=='halfdt':
  setup=setup.replace('/H3D/DT','/DT\n0.45 0\n/H3D/DT')
 task=cmd+'\n'+setup+f"""
k={k!r};folder={folder!r};action='read'
for _ in range(46):
 if psutil.virtual_memory().available>1.25*2**30:break
 time.sleep(4)
d=begin(k,folder,{until!r})
assert run(d,'engine',['-i',k+'_0001.rad','-nt','4'])==0,(d/'engine.log').read_text('latin1')[-650:]
"""+worker
 t=pc(task,wait=720)
 q=json.loads(t.splitlines()[-1]);s=q['summary']
 a=np.frombuffer(zlib.decompress(base64.b64decode(q['array'])),dtype='<f8').reshape(-1,len(s['keys']))
 assert a.shape[0]==s['count']
 d.mkdir(parents=True)
 (d/'summary.json').write_text(json.dumps(s,indent=1));np.save(d/'hist.npy',a)
 print(k,s['cycles'],s['peak'],s['time'],s['finalSpeed'],s['added'],flush=True)
if __name__=='__main__':
 for k in sys.argv[3:]:
  print(time.ctime(),k,flush=True)
  try:extend(k,sys.argv[1],sys.argv[2])
  except Exception as e:print(str(e)[-880:],flush=True)
