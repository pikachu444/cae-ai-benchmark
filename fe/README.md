# FE reference data, study 1

`study1/generators/` holds the deck generators that produced the solved study-1 batch (tag `archive/laptop-study`, unchanged). They rebuild every train, validation, test and contact-study design in `conf/index.csv` with its recorded parameters. The out-of-range designs are refused by the range check.

Do not use the generators in the archived `crashbench` package for study 1. They differ from the solved batch:

| Example | `crashbench` package | Solved batch |
|---|---|---|
| E09 | tray rim at -55 mm, 8 mm between floor and module | rim at -60 mm, 12 mm |
| E02 | fixed 65.05 ms end time | end time grows with gauge and angle |

## Conversion and quality gate

`convert/` holds the code that turned the OpenCourant output into the Zarr training data: `to_zarr.py` (converter), `qc.py` (quality gate, rule `contact-ke-v2`), `history.py` (force and energy histories) and `run_opencourant.ps1` (Windows runner; set `OPENCOURANT` to the solver folder). The Python files behave as in the solved batch (tag `archive/laptop-study`, folder `sims/`). The E02 end-time rule reads the deck generators, so put them on the path:

    PYTHONPATH=fe/study1 python fe/convert/to_zarr.py RUN_DIRECTORY NEW_STORE.zarr

## Quality check before use

`gate.py` is the one check that every analysis has to pass before it is used for training or scoring. A missing value counts as a failure.

| Analysis | Limits |
|---|---|
| Crash (OpenCourant) | normal termination, no negative volume, energy error below 5 % over the whole run, hourglass energy below 10 % globally and per part, time step drop below 10 |
| Static (CalculiX) | solver finished without errors, applied force equal to the nominal force, SICN of every element at least 0.03. If an element outside the scored part is below 0.03, the design is solved again without it and the scored part may change by at most 0.1 % |

`conf/quality.csv` holds the result for every analysis of both studies, the test designs included, with the measured values and, where a file was kept, its SHA-256. The three rejected crash runs are listed as failed. `to_zarr.py` (command line), `run_tmax.py` and the scripts that solve or pack extra designs stop when the check fails or a record is missing. The tests on every push stop when a design in the study tables has no passed record. New scripts call the same functions:

    from gate import crash, static, require
    crash(run_directory)                  # after solving
    require(run_ids)                      # before packing training data or scoring

The older packing scripts in `src/` are not changed while the training queue checks their file hashes. For them the check of the study tables applies.

    python fe/gate.py index conf/index.csv study2/conf/split.csv

## Maxima

`study1/run_tmax.py` solves designs with OpenCourant and requests TMAX, the maximum over all solver cycles, so a reported maximum does not depend on the output step. The TMAX cards have to be in the engine file before the starter runs. Added later, the engine reports no error and writes zeros.

`study1/tmax_reference.csv` lists the values for the 124 test designs. `study1/quantities.py` defines the compared maximum of each example once, for FE and for the models: largest displacement magnitude over a fixed node set.

| Example | Node set |
|---|---|
| E01, E02, E05, E06 | struck edge |
| E03 | mid-span section |
| E04 | plate |
| E07 | bumper |
| E08 | inner panel |
| E09 | both modules |
| E10 | cross member (the dash panel stays below 0.3 mm in 6 of 7 test designs) |

The 124 designs were solved a second time with one thread and the quality check. All passed, and the maxima agree with the table within 0.005 %. The records are in `conf/quality.csv` under the purpose `maximum`:

    python fe/gate.py index --purpose maximum fe/study1/tmax_reference.csv

E10 depends on the number of solver threads, because contact and buckling amplify rounding differences. Table: change of the displacement maximum over the 0.5 ms output, and in brackets the root-mean-square change of the cross-member displacement over all times.

| Design | 1 thread against the data solve | 4 threads against 1 thread |
|---|---|---|
| E10_0069 | 16.9 % (20.2 %) | 24.9 % (29.4 %) |
| E10_0060 | 1.8 % (6.6 %) | 1.3 % (3.6 %) |
| E10_0063 | 1.7 % (5.3 %) | 0.9 % (4.1 %) |
| E10_0029 | 0.1 % (11.6 %) | 0.1 % (9.7 %) |
| E10_0019, E10_0025, E10_0065 | at most 0.9 % (1.5 %) | at most 0.2 % (1.3 %) |

E10_0069 has no single correct maximum: runs with the same input differ by about a quarter. Report the E10 maximum with and without it. In E01 to E09 the maximum changes by at most 0.5 %.

`tools/review36/fine36.py` scores the 0.5 ms output next to the frozen 2 ms score and compares the predicted maximum with the TMAX value.

## Extra small-angle E02 designs

Every model misses the two E02 validation designs near 2 degrees (52 to 174 % relative L2) and stays below 10 % on the other four. Only seven training designs lie below 4 degrees. `study1/extra_e02.py` draws 12 more training designs, `E02_0201` to `E02_0212`, spread evenly over 0 to 5 degrees without looking at validation or test designs. Solve them with TMAX:

    python extra_e02.py > extra.csv
    python run_tmax.py OUTPUT --index extra.csv --split train --jobs 4

All 12 were solved with OpenCourant and pass the study-1 quality gate (`study1/extra_e02_results.csv`).

They show why the range is hard. Between about 2 and 5 degrees the tube either crushes along its axis (struck edge moves less than 25 mm sideways) or tilts over (36 to 122 mm), and gauge decides which: at 3.7 degrees and 1.50 mm it crushes, at 3.9 degrees and 1.67 mm it tilts. The two failed validation designs lie at this change. `E02_0208` (2.92 degrees, 1.65 mm) happens to be close to validation design `E02_0074` (2.63 degrees, 1.61 mm), which has to be stated with any improvement on it.

At 800 updates (seed 41) the additions do not help yet: validation error goes from 36.7 to 37.3 % with Transolver and from 41.6 to 40.4 % with MeshGraphNet. At that length the models also miss the crushing designs they are trained on, predicting 10 to 60 mm of sideways motion where FE has almost none, so the short test cannot separate missing data from unfinished training. A second test trains Transolver only on the designs below 8 degrees for 1,200 updates, where the training designs are fitted. Going from 13 to 25 designs moves `E02_0074` from 65 to 39 % and `E02_0039` from 131 to 120 % (one seed, old output scale).

FE itself shows how sharp the change is. The closest first-batch training design differs from `E02_0039` by 52 %, and the closest added one still by 26 %. For the four validation designs that the models predict well, the closest training design differs by 4 to 5 %. The additions are therefore worth a full-length E02 comparison, and an error near 26 % at `E02_0039` would already match the nearest solved design.

They are not part of the frozen v2 split. Results trained with them are reported next to the original ones, never in their place.

## Known limits

- E03 ends at 10.05 ms. In 53 of 142 designs (43 train, 6 validation, 4 test) the impactor is still moving, so the compared value is the maximum up to 10 ms, for FE and models alike. Solved to 30 ms, the four test designs peak higher:

| Design | Up to 10 ms (mm) | Whole event (mm) | Peak time (ms) |
|---|---:|---:|---:|
| E03_0001 | 59.7 | 64.8 | 14.5 |
| E03_0035 | 54.3 | 55.6 | 12.0 |
| E03_0037 | 73.8 | 101.5 | 22.0 |
| E03_0039 | 47.7 | 49.0 | 12.0 |

- The models output every 0.5 ms. Even exact values at those times miss the TMAX value by up to 10.4 % in E09 (3.1 % on average) and at most 0.9 % elsewhere.
- Folding is sensitive to rounding. The rerun and the original batch, on different machines, stop the impactor within 0.05 % in E02, E03, E04, E08 and E09, within 0.21 % in E05 and E07, but up to 1.1 % apart in E06, 2.5 % in E01 and 6.5 % in E10.
- E02 has a clamped edge and no floor. In strongly crushed designs folds pass below the clamped plane.

`study1/extra_e02_index.csv` lists the 12 designs with the columns of `conf/index.csv`. `tools/review38/pack38.py` merges them with the 40 existing training designs into a separate training pack.
