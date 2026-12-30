#!/bin/bash
# Start the E07 stress trial once, in one place, after all 102 main runs have a receipt and the laptop queue is closed.
# Kaggle when it has 3.5 h of GPU time free (two GPUs, about 3 h), otherwise the laptop (about 6 to 7 h).
# The choice is written to batches/cae-stress42-e07/where before anything starts and is never changed here,
# so the trial cannot run twice. Then follow it and fetch the results. Runs in tmux, not in a Claude session.
#   Stop before the start: touch batches/cae-stress42-e07/STOP     DRY=1: print the choice once and leave
KAG="$PHASE01/kag42"; BATCH=$KAG/batches/cae-stress42-e07; REF=$KAGGLE_USER/cae-stress42-e07; LAPTOP=$CAE_LAPTOP
[ -n "$DRY" ] || { exec 9>$BATCH/lock; flock -n 9 || { echo "already running"; exit 1; }; }
cd $KAG/../v2 && source out/review37/env.sh; export PATH="$(dirname "$api"):$HOME/.local/bin:$PATH" PYTHONPATH="$PWD/src:$PYTHONPATH"
SSH="ssh -oBatchMode=yes -oConnectTimeout=20 $LAPTOP"
free() { $api -c "
from operator8 import quota
q=quota();print(round((q['allowed_s']-q['used_s']-q['reserved_s'])/3600,2))" 2>/dev/null | tail -1; }
lap() { $SSH "$CAE_LAPTOP_PY -X utf8 -B $CAE_STRESS42/lap_stress42.py state" 2>/dev/null | sed -n 's/^STRESSLAP //p'; }
get() { python3 -c "import json,sys;v=json.loads(sys.argv[1] or '{}').get(sys.argv[2]);print('' if v is None else v)" "$1" "$2" 2>/dev/null; }
enough() { python3 -c "import sys;sys.exit(not float(sys.argv[1] or 0)>=3.5)" "$1" 2>/dev/null; }
echo "$(date) waiting until all 102 main runs are verified"
while [ ! -e $BATCH/where ]; do
  [ -e $BATCH/STOP ] && { echo "$(date) stopped by file"; exit 0; }
  s=$(lap); h=$(free)
  [ -n "$DRY" ] && { echo "main finished: $(get "$s" main), verified $(get "$s" verified), Kaggle hours $h, choice: $(enough "$h" && echo kaggle || echo laptop)"; exit 0; }
  if [ "$(get "$s" main)" = True ] && [ -n "$h" ]; then
    enough "$h" && w=kaggle || w=laptop
    echo $w > $BATCH/where; echo "$(date) CHOSEN $w (Kaggle hours $h)"
  else sleep 600; fi
done
w=$(cat $BATCH/where); mkdir -p $BATCH/received
if [ $w = kaggle ]; then
  while [ ! -e $BATCH/submitted ]; do
    r=$(kaggle kernels push -p $BATCH/kernel 2>&1 | grep -v outdated); echo "$(date) $r"
    if echo "$r" | grep -q 'successfully pushed'; then date -Is > $BATCH/submitted; echo "$(date) STARTED on Kaggle"
    elif echo "$r" | grep -qiE 'Maximum batch GPU session|429|timed out|connection|50[0-9]'; then sleep 900
    else echo "$(date) REVIEW: refused"; exit 1; fi
  done
  until s=$(kaggle kernels status $REF 2>&1 | grep -oE 'WorkerStatus\.(COMPLETE|ERROR|CANCEL\w*)'); do sleep 600; done
  echo "$(date) $s"; kaggle kernels output $REF -p $BATCH/received 2>&1 | tail -1
else
  n=0
  while :; do
    s=$(lap)
    if [ -n "$(get "$s" done)" ]; then echo "$(date) laptop finished: $s"; break; fi
    if [ "$(get "$s" active)" = False ]; then
      [ $n -ge 12 ] && { echo "$(date) REVIEW: started $n times"; exit 1; }
      n=$((n+1)); $SSH 'schtasks /Run /TN CAE-Stress42-E07' >/dev/null 2>&1; echo "$(date) START $n on the laptop, finished runs $(get "$s" runs)"
    fi
    sleep 600
  done
  scp -qr $LAPTOP:$CAE_STRESS42/out/. $BATCH/received/
fi
echo "$(date) FETCHED $(ls $BATCH/received/*/result.json 2>/dev/null | wc -l) of 14 results"
