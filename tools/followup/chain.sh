# PHASE01 is the folder that holds v2 (this repository) and the test folders beside it.
: "${PHASE01:?}"
# The three follow-up tests one after the other. Stops if one of them does not finish all its runs.
# To stop: touch Phase01/chain.STOP (between tests) or the STOP file of the running test.
cd "$PHASE01"
all(){ [ "$(ls $1/runs/*/result.json 2>/dev/null | wc -l)" -eq "$2" ]; }
go(){ # folder driver runs
  [ -e chain.STOP ] && { echo "stopped before $1"; exit 1; }
  rm -f $1/STOP
  ( umask 077; here=$PWD/$1; cd v2; source out/review37/env.sh
    export PYTHONPATH="$here:$V/tools/review38:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
    "$api" -Bu $here/$2 --run 2>&1 | tee -a $here/drive.log )
  all $1 $3 || { echo "$1 did not finish"; exit 1; }
}
while pgrep -f "drive39.py --run" >/dev/null; do sleep 15; done
all long39 6 || { echo "long39 did not finish"; exit 1; }
go e05extra/thick40 drive40.py 2
go e02extra/run52 drive41.py 7
echo "all done $(date -u)"
