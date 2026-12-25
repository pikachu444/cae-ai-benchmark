# PHASE01 is the folder that holds v2 (this repository) and the test folders beside it.
: "${PHASE01:?}"
umask 077
cd "$PHASE01"/v2
source out/review37/env.sh
here="$PHASE01"/e05extra/thick40
export PYTHONPATH="$here:$V/tools/review38:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
"$api" -Bu $here/drive40.py --run 2>&1 | tee -a $here/drive.log
echo "exit ${PIPESTATUS[0]} $(date -u)" | tee -a $here/drive.log
exec bash
