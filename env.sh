umask 077
export V="$HOME/projects/CAE-AI-Benchmark/Phase01/v2" C="$HOME/projects/crashtral" H="$HOME/projects/hidenn-study" B="$HOME/projects/CAE-AI-Benchmark/Phase02/geometry_v2"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CCX_NPROC_EQUATION_SOLVER=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$V/src:$C/comparison/work/src632/src:$C/comparison/work/cpu:$C/comparison/work/deps:$C/crashbench:$H/.venv/lib/python3.12/site-packages:$H/src:$H/examples"
py=$C/.venv/bin/python
hp=$H/.venv/bin/python
cd "$V"

