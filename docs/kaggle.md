# Training on two Kaggle T4s

Use one process per GPU. Each specialist gets the same **18 minutes of training**
by default. Leave room in the 12-hour session for setup, validation, test scoring
and saving outputs. A checkpoint can only be recovered if its files survive the session.

## Package a private dataset

From the checkout that owns the data, use the batch's published `data/index.csv`.
If rebuilding it offline, run `crashbench sim batch --reindex` beside the original
`sims/batch_plan.csv`. The full plan fixes each split even while results are arriving.
Run this Python snippet from the checkout root to archive exactly one index snapshot.
It includes hidden Zarr metadata and the batch's `.verified` files.

```python
import csv, io, zipfile
from pathlib import Path

data = Path("data")
index = (data / "index.csv").read_bytes()
rows = list(csv.DictReader(io.StringIO(index.decode("utf-8-sig"))))
stores = [data / r["example"] / (r["run_id"] + ".zarr") for r in rows]
assert stores and all((p / ".verified").is_file() for p in stores)
with zipfile.ZipFile("crashbench-data.zip", "x", allowZip64=True) as archive:
    archive.writestr("data/index.csv", index)
    for store in stores:
        for path in store.rglob("*"):
            if path.is_file():
                archive.write(path, path.as_posix())
```

Create a **private** Kaggle Dataset from the ZIP, preserving the extracted
`data/<example>/<run_id>.zarr/` tree. Attach that dataset version to a private
notebook, enable Internet for installation and choose two T4s. Keep the same dataset
version across sessions. Training reads `split` from the CSV. The original store label
is recorded as `plan_split` in new indexes. Only `train` contributes to fitting and
normalization unless the YAML sets `data: {include_contact_study: true}`. Validation
selects the model, `test` measures its performance and `ood` is for separate evaluation.

## Notebook cells

### 1. Install and locate the profiles

For a base install with the bundled training profiles, use
`%pip install git+https://github.com/pikachu444/crashbench@main`.
For the examples below, get the profiles and install the PhysicsNeMo extra from
the same checkout instead. Record the revision and reuse it on restart.

```python
!git clone --depth 1 --branch main https://github.com/pikachu444/crashbench.git /tmp/crashbench
%cd /tmp/crashbench
!git rev-parse HEAD
%pip install ".[physicsnemo]"
```

### 2. Check the resolved PyTorch build

Restart the notebook kernel if pip changed an already imported PyTorch, then
return to `/tmp/crashbench`. Match the [PyG binary wheel](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)
to the installed PyTorch and its CUDA runtime. Check the [wheel list](https://data.pyg.org/whl/)
if the combination is unavailable.

```python
import subprocess, sys, torch

print(torch.__version__, torch.version.cuda, torch.cuda.device_count())
assert torch.version.cuda and torch.cuda.device_count() >= 2
version = ".".join(torch.__version__.split(".")[:2]) + ".0"
cuda = "cu" + torch.version.cuda.replace(".", "")
wheel_page = f"https://data.pyg.org/whl/torch-{version}+{cuda}.html"
result = subprocess.run([sys.executable, "-m", "pip", "install", "--no-index",
                         "--only-binary=:all:", "--no-deps", "-f", wheel_page, "torch-scatter"])
if result.returncode:
    print("Check the wheel page above. PyG scatter is also supported.", wheel_page)
```

Crashbench prefers native `torch_scatter`, then `torch_geometric.utils.scatter`,
then the limited pure-Torch implementation in `third_party/torch_scatter_shim`.
The Linux extra needs no separate shim install. If the resolved PyTorch build
cannot see both GPUs, fix the runtime before launching the jobs.

### 3. Check the read-only mount

Set `data` to the directory containing the extracted index and example directories.
An explicit `--index /path/to/other.csv` can select another CSV while `--data-root`
still locates the stores. Without a data root, stores are relative to the index.

```python
import csv
from pathlib import Path

data = Path("/kaggle/input/crashbench-data/data")  # use the actual mount
runs = Path("/kaggle/working/runs")
profile = Path("/tmp/crashbench/configs/train/kaggle_specialist.yaml")
with (data / "index.csv").open(encoding="utf-8-sig") as stream:
    rows = list(csv.DictReader(stream))
assert rows and all((data / r["example"] / (r["run_id"] + ".zarr") / ".verified").is_file()
                    for r in rows)
print(len(rows), "verified runs")
```

### 4. Launch independent jobs

Both jobs start before either is awaited. Each writes its own run directory.
Use an example with populated training, validation and test splits.

```python
import subprocess

jobs = []
for gpu, model in enumerate(["crashtral_s", "meshgraphnet"]):
    jobs.append(subprocess.Popen([
        "crashbench", "train", "--config", str(profile), "--example", "E01",
        "--model", model, "--data-root", str(data), "--output-dir", str(runs),
        "--device", f"cuda:{gpu}", "--resume", "auto",
    ]))
codes = [job.wait() for job in jobs]
assert codes == [0, 0], codes
```

For a **restartable grid**, use this cell instead. Each process trains its grid
sequentially, skips finished runs and resumes partial ones. Separate output roots
give each process its own `sweep_status.csv`.

```python
jobs = []
for gpu, models in enumerate([["crashtral_s", "crashtral_m", "meshgraphnet_ar", "figconvunet"],
                               ["meshgraphnet", "transolver", "geotransolver"]]):
    jobs.append(subprocess.Popen([
        "crashbench", "sweep", "specialist", "--config", str(profile),
        "--examples", "E01..E10", "--models", *models, "--budget-min", "18",
        "--device", f"cuda:{gpu}", "--data-root", str(data),
        "--output-dir", str(runs / f"gpu{gpu}"),
    ]))
codes = [job.wait() for job in jobs]
assert codes == [0, 0], codes
```

### 5. Resume after a timeout

Training saves `last.pt` at startup, after the first step, at regular intervals and at the end.
Only training and logging consume the budget. A timeout during validation repeats
that validation on resume. For a fixed number of steps, use `--max-steps N` in
place of a time budget and keep the same total on resume.
The profile sets `minutes: 18` and `checkpoint_every_min: 20`, so a default specialist
finishes before the first regular interval. For more recovery points, lower the interval
**before** starting the sweep. Progress since the last saved checkpoint may be lost.
Keep the entire run tree, including `last.pt`, `best.pt` when available, and the
manifests. Save notebook outputs or back them up before the session expires.
An unexpected timeout can discard unsaved files in `/kaggle/working`.

On a fresh session, repeat setup and attach the previous saved outputs as input.
If the working directory already contains the runs, skip this copy. Otherwise,
copy into a fresh writable directory before rerunning the grid cell.

```python
import shutil

previous = Path("/kaggle/input/previous-notebook-output/runs")  # adjust to the saved output
shutil.copytree(previous, runs)
```

For individual jobs, rerun only unfinished commands. `--resume auto` looks for
`<output-dir>/<run-name>/last.pt`. An explicit `--resume /path/to/last.pt` selects
a checkpoint directly. The elapsed training time counts toward the original budget.
Keep the same configuration. `--resume-force` bypasses the hash check for a deliberate
change. The presence of `model.pt` marks a finished run and protects its directory
from overwrites. Use a fresh `--name` for a new experiment.

### 6. Collect results

Inspect `metrics.jsonl`, `val.json` and `test.json` where splits are available.
With validation data, `best.pt` holds the weights with the lowest validation loss.
`model.pt` holds the model selected for evaluation and transfer. To score OOD rows
for the first individual job, run the following cell if E01 has OOD data.

```python
subprocess.run(["crashbench", "eval", str(runs / "crashtral_s_specialist_E01"),
                "--split", "ood", "--device", "cuda:0"], check=True)
```

Save the notebook outputs and download the `runs/` directory from the saved
version's Output tab. Alternatively, from a local machine with an authenticated
[Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md), run
`kaggle kernels output OWNER/NOTEBOOK-SLUG -p ./results`.
