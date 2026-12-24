set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
p=../../../hidenn-study/.venv/bin/python
test -f results/09/replay.json
test -f results/CrashtralLite_S/recovered.json
test -f results/Transolver_2x32/recovered.json
"$p" -B src/review.py
"$p" -B src/verify.py
"$p" -B src/notes.py
test ! -e SHA256SUMS
{
 find -L src report dyn logs results part[0-9]* nominal long tail release phone interrupted -type f ! -path '*/__pycache__/*' -print0
 printf '%s\0' REVIEW.ko.md ../systems_v2/work/09_designs.csv ../pilot_010209/dyn/manifest.csv ../pilot_010209/results/09/test.npz ../reliability_010209/report/stepcheck.csv ../systems_v2/step/09{A,B}.step ../pilot_010209/phone/step/P*.step
} | LC_ALL=C sort -zu | xargs -0 sha256sum >SHA256SUMS
sha256sum -c --quiet SHA256SUMS
wc -l SHA256SUMS
