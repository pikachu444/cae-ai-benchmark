# Tests after the main training

They run on the same notebook as the main training, with the same training code, learning rate, seed (41) and batch size (1). The main results stay as they are, and each test has its own folder and records.

| Folder | Question | Runs |
|---|---|---|
| `long39/` | Are 8,000 updates enough? | Crashtral lite-5M and Transolver on E05 and E01 with 24,000 updates, and Transolver again with 8,000 |
| `e05extra/` | Are E05 errors large because thick tubes are rare in the training data? | lite-5M with 24 new thick designs: 104 designs (24 thin ones left out) and 128 designs (all kept) |
| `e02extra/` | Do 12 more low-angle E02 designs help? | All seven models on 52 training designs instead of 40 |
| `long42/` | How do all 102 combinations compare after 24,000 updates? | 102 runs, in progress |
| `long42x/` | Can the PhysicsNeMo models also train on Kaggle? | Private Kaggle batches for `long42/` |
| `stress42/` | Can the PhysicsNeMo models also learn stress and plastic strain? | Code ready and checked on the CPU, E07 trial starts after the 102 main runs |
| `phone_resume/` | none | Start-permission service for the phone runs that wait in the Kaggle queue |

Results: `RESULTS.md`.

`chain.sh` runs the three tests one after the other and stops if one of them does not finish.

In each test, `drive*.py` runs on the server and gives the notebook one run at a time. The other runner (`long39.py`, `thick40.py`, `extra02.py`) does the training on the notebook. `plan.json` fixes the runs and the file hashes. `phone_resume/` and the drivers need the modules of the earlier `tools/review*` folders.

On the server these folders lie beside this repository, not inside it, so the scripts take that place from `PHASE01`. The training data, solver output, checkpoints, results and the frozen `application*.json` files are not in the repository.
