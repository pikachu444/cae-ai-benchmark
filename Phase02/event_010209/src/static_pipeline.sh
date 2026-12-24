set -e
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
../../../hidenn-study/.venv/bin/python -B src/check_static.py --wait
export PYTHONPATH="$PWD/../../../crashtral/comparison/work/cpu:$PWD/../../../crashtral/comparison/work/deps:$PWD/../../../hidenn-study/.venv/lib/python3.12/site-packages"
test ! -d results/09
../../../crashtral/.venv/bin/python -B src/static.py
../../../crashtral/.venv/bin/python -B src/static_replay.py
