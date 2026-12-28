# PhysicsNeMo models on Kaggle for the 24,000-update training

`../long42` gives Kaggle only the two Crashtral sizes. These files let the five other models run there too, with the same settings, data, split, seed, order of designs and number of updates. The training statements are cut out of `../long42/entry.py` unchanged; PhysicsNeMo is installed from a private offline dataset.

| File | Role |
|---|---|
| `nemo42.py` | Builds the private kernel: worker, checked settings, hashes of every file |
| `build_probe.py`, `test_probe.py` | Short trial of the models and its offline checks (in `probe/` beside the others) |
| `plan42x.py` | Chooses runs the notebook will not reach soon |
| `lap42x.py` | Notebook side: takes a run (`STOP` file with the batch name), checks and files the results |
| `drive42x.py`, `submit42.py`, `run42x.sh` | Server side: build, submit once, wait, collect |

The notebook queue keeps running. It started before other models were accepted from Kaggle, so a checked result enters the ledger when the queue has passed that run.

Trial on two T4s, 29 December 2026. After 200 updates of E01 the validation errors match the notebook: Transolver 39.169 and 39.169 %, GeoTransolver 139.392 and 139.391 %, MeshGraphNet 34.693 and 34.282 %, MeshGraphNet-AR 132.480 and 131.707 %, FIGConvUNet 28.185 and 28.869 %. "shared" means two copies on one GPU: each takes about twice as long, so one run per GPU is used.

| Case | s per update | Scoring s | Peak allocated MiB |
|---|---|---|---|
| E01 transolver first200 | 0.077 | 0.6 | 225 |
| E01 meshgraphnet first200 | 0.101 | 0.9 | 340 |
| E01 meshgraphnet_ar first200 | 0.124 | 9.5 | 386 |
| E01 figconvunet first200 | 0.116 | 2.2 | 741 |
| E10 transolver speed | 0.329 | 1.3 | 777 |
| E10 meshgraphnet speed | 0.542 | 2.1 | 1312 |
| E10 figconvunet speed | 0.326 | 3.9 | 1426 |
| E10 meshgraphnet_ar speed | 0.555 | 39.1 | 1311 |
| E9 transolver speed | 0.155 | 1.5 | 332 |
| E9 meshgraphnet speed | 0.340 | 4.3 | 1021 |
| E9 figconvunet speed | 0.153 | 4.8 | 752 |
| 09 transolver speed | 0.463 | 1.9 | 951 |
| 09 figconvunet speed | 0.356 | 5.0 | 1372 |
| 09 meshgraphnet speed | 1.306 | 6.4 | 3731 |
| E01 geotransolver first200 | 0.118 | 9.6 | 892 |
| E9 geotransolver speed | 0.172 | 2.4 | 1485 |
| E10 geotransolver speed | 0.503 | 37.9 | 3662 |
| 09 geotransolver speed | 0.587 | 3.0 | 4730 |
| E01 transolver shared | 0.171 | 0.0 | 225 |
| E01 transolver shared | 0.171 | 0.0 | 225 |
| E01 meshgraphnet shared | 0.230 | 0.0 | 340 |
| E01 meshgraphnet shared | 0.216 | 0.0 | 340 |
| E01 geotransolver shared | 0.221 | 0.0 | 892 |
| E01 geotransolver shared | 0.223 | 0.0 | 892 |
