# PHASE01 is the folder that holds v2 (this repository) and the test folders beside it.
: "${PHASE01:?}"
# Restart after a crash. Ends for good on a clean finish, a STOP or a finished kernel.
umask 077
cd "$PHASE01"/v2
source out/review37/env.sh
here="$PHASE01"/phone_resume
export PYTHONPATH="$here:$V/tools/review38:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
F=out/review10/cae-v16-r28-phone
while [ ! -e $F/STOP ] && [ ! -e $F/terminal.json ]; do
  "$api" -Bu $here/resume28.py --run 2>&1 | tee -a $here/resume.log
  echo "exit ${PIPESTATUS[0]} $(date -u)" | tee -a $here/resume.log
  sleep 10
done
exec bash
