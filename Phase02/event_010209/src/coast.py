from start import *
def stage(k,stop='36',old='long',folder='tail',idx=2,read=False):
 d=here/folder/k
 assert not d.exists()
 task=cmd+f"\nk={k!r};folder={folder!r};stop={stop!r};old={old!r};idx={idx};action='read'\n"+r"""
for i in range(61):
 if psutil.virtual_memory().available>1.18*2**30:break
 time.sleep(4)
assert psutil.virtual_memory().available>1.18*2**30 and shutil.disk_usage('C:/').free>18*2**30
assert not [p for p in psutil.process_iter() if p.name().lower().startswith(('engine_win64','starter_win64'))]
orig=out/old/k;d=out/folder/k
rst=orig/(k+'_%04d_0001.rst'%(idx-1))
s=(orig/(k+'_%04d.rad'%(idx-1))).read_text();before=re.search('/RUN/.+?\n(.+)\n',s)[1]
s=s.replace('/%d/\n%s\n'%(idx-1,before),'/%d/\n%s\n'%(idx,stop)).replace('\n0 0.05\n','\n%s 0.05\n'%before)
assert '/%d/\n%s\n'%(idx,stop) in s
d.mkdir(parents=True,exist_ok=False)
shutil.copyfile(rst,d/rst.name)
deck=d/(k+'_%04d.rad'%idx);deck.write_text(s)
assert sha(rst)==sha(d/rst.name)
(d/'input.json').write_text(json.dumps(dict(k=k,engine=sha(ex/'engine_win64.exe'),rst=sha(rst),original=sha(root/k/(k+'.k')),deck=sha(deck),at=time.time())))
assert run(d,'engine',['-i',deck.name,'-nt','4'])==0,(d/'engine.log').read_text('latin1')[-850:]
print([p.name for p in d.iterdir()])
"""+worker.replace('0001.out',f'{idx:04d}.out').replace("k+'T01'","k+'T%02d'"%idx)
 task=task.replace("f=d/(k+'.h3d')","f,=d.glob('*.h3d')")
 if read:task=task[:task.index('for i in range(61):')]+task[task.index('import numpy as np'):]
 t=pc(task,wait=720)
 q=json.loads(t.splitlines()[-1]);s=q['summary']
 a=np.frombuffer(zlib.decompress(base64.b64decode(q['array'])),dtype='<f8').reshape(-1,len(s['keys']))
 assert a.shape[0]==s['count']
 d.mkdir(parents=True)
 (d/'summary.json').write_text(json.dumps(s,indent=1));np.save(d/'hist.npy',a)
 print(k,s['cycles'],s['peak'],s['time'],s['finalSpeed'],s['added'],flush=True)
if __name__=='__main__':
 for k in sys.argv[1:]:
  print(time.ctime(),k,flush=True)
  try:stage(k.lstrip('+'),read=k.startswith('+'))
  except Exception as e:print(str(e)[-1000:],flush=True)
