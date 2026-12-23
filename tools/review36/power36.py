"""Read GPU counters over one SSH stream, without changing notebook settings."""
import base64,json,subprocess,sys,fcntl
from context import V,now,rd,sha,commit,dump
from lane25 import SSH
from install26 import REMOTE

OUT=V/'out/review36'
REMOTE_CODE="""
import time,subprocess,json
for i in range(1440):
    t=time.time()
    data=subprocess.check_output(['nvidia-smi','--query-gpu=power.draw,power.limit,clocks.sm,utilization.gpu,clocks_event_reasons.sw_power_cap','--format=csv,noheader,nounits'],timeout=6,text=True).strip().split(',')
    print(json.dumps(dict(zip(('t','power.draw','limit','clocks.sm','utilization.gpu','sw_cap'),[t]+[x.strip() for x in data]))),flush=True)
    time.sleep(max(0,10-(time.time()-t)))
"""

if __name__=='__main__':
    assert sys.argv[1:]==['--observe']
    with (OUT/'meter.lock').open('a') as gate:
        fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
        script="import base64;exec(base64.b64decode('"+base64.b64encode(REMOTE_CODE.encode()).decode()+"'))"
        assert '"' not in script
        proc=subprocess.Popen(SSH+[REMOTE+' -Bu -c "'+script+'"'],stdout=subprocess.PIPE,text=True)
        with (OUT/'power.jsonl').open('a') as out:
            for line in proc.stdout:
                obj=json.loads(line)
                assert obj['t']>0
                print(json.dumps(obj),file=out,flush=True)
        sys.exit(proc.wait())
