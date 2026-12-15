"""Run with python -m unittest discover -s tests -t ."""
import os

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import torch

torch.set_num_threads(2)
