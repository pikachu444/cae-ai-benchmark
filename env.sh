umask 077
export V="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export C="$HOME/projects/crashtral" H="${HIDENN_DATA:-$HOME/projects/hidenn-study}"
export B="$HOME/projects/CAE-AI-Benchmark/Phase02/geometry_v2"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CCX_NPROC_EQUATION_SOLVER=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$V/src:$C/comparison/work/src632/src:$C/comparison/work/cpu:$C/comparison/work/deps:$C/crashbench"
py="${BENCHMARK_PYTHON:-$V/.venv/bin/python}"
hp="$py"
cd "$V"
