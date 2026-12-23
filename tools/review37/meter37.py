"""Continue the same read-only telemetry at ten-second intervals while the roster needs it.

One exclusive file lock across SSH streams. Do not ask the device to stay
awake, change power state, or retry a disconnected remote collector.
"""
import fcntl
import time
import sys
import json
import subprocess
import base64
from context import rd,now,sha,commit
from policy37 import D
from power36 import OUT, REMOTE_CODE, REMOTE, SSH


def complete(folder):
    forecast=folder/"forecast.json"
    return ((folder/"STOP").exists() or (OUT/"STOP").exists() or
            (forecast.exists() and (folder/"closure.json").exists() and not rd(forecast)["tasks"]))


def main():
    with (OUT/"meter.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        observed=OUT/"power.jsonl"
        # A lock released on a local failure does not prove the remote sampling loop is finished.
        with observed.open() as stream:
            initial=[json.loads(line)["t"] for line in stream]
        assert len(initial)==1440 and initial[-1]-initial[0]>=14389
        print(now(),commit(),sha(__file__),flush=True)
        for _ in range(30):
            if complete(D):
                break
            script="import base64;exec(base64.b64decode('"+base64.b64encode(REMOTE_CODE.encode()).decode()+"'))"
            assert '"' not in script
            p=subprocess.Popen(SSH+[REMOTE+' -Bu -c "'+script+'"'],stdout=subprocess.PIPE,text=True)
            count=0
            with observed.open("a") as out:
                for line in p.stdout:
                    record=json.loads(line)
                    assert record["t"]>initial[-1]
                    initial.append(record["t"])
                    print(json.dumps(record),file=out,flush=True)
                    count+=1
            assert p.wait()==0 and count==1440
            print(now(),count,flush=True)


if __name__=="__main__":
    assert __debug__ and sys.argv[1:]==["--after-meter"]
    main()
