#!/bin/bash
# Follow one batch: submit when Kaggle has a free session (it allows two), then wait, check and file the results.
#   run42x.sh SLUG NEED SECONDS KEEP     stop: touch batches/SLUG/STOP
cd "$PHASE01/v2" && source out/review37/env.sh
export PATH="$(dirname "$api"):$HOME/.local/bin:$PATH" PYTHONPATH="$PWD/src:$PYTHONPATH"
d=../kag42/batches/$1
while :; do
  [ -e $d/STOP ] && exit 0
  if [ -e $d/reply.json ]; then
    grep -q '"error": ""' $d/reply.json && break
    grep -q 'Maximum batch GPU session count' $d/reply.json || { date; echo "REVIEW: refused"; cat $d/reply.json; exit 1; }
    mkdir -p $d/refused; n=$(ls $d/refused | wc -l); mv $d/attempt.json $d/refused/attempt-$n.json; mv $d/reply.json $d/refused/reply-$n.json
    sleep 600; continue
  fi
  [ -e $d/attempt.json ] && { date; echo "REVIEW: attempt without reply"; exit 1; }
  $api -B ../kag42/drive42x.py send "$@" 2>&1 | grep -v outdated | tail -3; [ -e $d/attempt.json ] || sleep 600
done
date; echo "submitted $1"
exec $api -B ../kag42/drive42x.py watch $1
