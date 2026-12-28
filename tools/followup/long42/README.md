# 24,000-update training

All 102 combinations of the main training are trained again from scratch with 24,000 updates: same design split, seed 41 and batch size 1, with the learning-rate schedule stretched to 24,000 updates. Every 200 updates the validation designs are scored. The last weights are compared, not the best ones. Four runs come from `../long39`. E02 keeps its 40 training designs and E05 its 104.

| File | Role |
|---|---|
| `prepare.py` | Writes the fixed list of 102 runs with the hashes of their settings and data |
| `queue24.py`, `entry.py` | Notebook: one run at a time, continues from a saved state after a memory pause |
| `cloud42.py`, `pack42.py`, `t4_worker.py`, `check_cloud42.py` | Private Kaggle runs (two GPUs), limited to the two Crashtral sizes |
| `oracle42.py` | Server side of the Kaggle runs: submit, watch, collect |
| `dataset.py` | Checks each finished run (updates, validation designs, hashes) before it is counted |
| `render24.py`, `publish.py` | Rebuild the HTML documents from their 8,000-update versions |
| `trends42.py`, `trend-template.html` | Validation error curves |

A run given to Kaggle has a `STOP` file with the batch name in its notebook folder, so that the notebook does not repeat it.

`CAE_PYTHON`, `CAE_SERVER` and `CAE_REMOTE` name the Python program, the SSH host and the server folder. This copy reads them from the environment; the running copy has them written in. Training data, checkpoints, the run list, the HTML baseline and credentials are not in the repository.
