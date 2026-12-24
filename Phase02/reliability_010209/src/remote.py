from pathlib import Path as P
import sys,json,re,os,psutil,subprocess,shutil,time,hashlib,base64,zlib
root=P('C:/SourceCodes/CAE-AI-Benchmark/Phase02/pilot_010209')
oc=P('C:/SourceCodes/.tools/opencourant-20261011/win64/OpenCourant')
out=root.parent/'reliability_010209'
ex=oc/'exec'; h3=oc/'extlib/h3d/lib/win64'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(d,tool,args,stdin=None):
 env={**os.environ,'RAD_CFG_PATH':str(oc/'hm_cfg_files'),'RAD_H3D_PATH':str(h3),'OMP_NUM_THREADS':'4','KMP_STACKSIZE':'400m','TEMP':str(d),'TMP':str(d),'PATH':os.pathsep.join([str(oc/'extlib/hm_reader/win64'),str(h3),str(oc/'extlib/intelOneAPI_runtime/win64'),os.environ['PATH']])}
 with (d/(tool+'.log')).open('xb') as f:return subprocess.run([str(ex/(tool+'_win64.exe'))]+args,env=env,cwd=d,stdout=f,stderr=subprocess.STDOUT,input=stdin).returncode
def fresh(k,folder,control):
 waited=0
 while psutil.virtual_memory().available<=1.15*2**30 and waited<180:
  time.sleep(4);waited+=4
 assert psutil.virtual_memory().available>1.15*2**30 and shutil.disk_usage('C:/').free>18*2**30
 assert not [p for p in psutil.process_iter() if p.name().lower().startswith(('engine_win64','starter_win64'))]
 d=out/folder/k;d.mkdir(parents=True,exist_ok=False)
 orig=root/k
 rst=orig/(k+'_0000_0001.rst');shutil.copyfile(rst,d/rst.name)
 assert sha(rst)==sha(d/rst.name)
 deck=d/(k+'_0001.rad');deck.write_text(control)
 (d/'input.json').write_text(json.dumps(dict(k=k,engine=sha(ex/'engine_win64.exe'),rst=sha(rst),original=sha(orig/(k+'.k')),deck=sha(deck),at=time.time())))
 rc=run(d,'engine',['-i',deck.name,'-nt','4'])
 return d,rc

