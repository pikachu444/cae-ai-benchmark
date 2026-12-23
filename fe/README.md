# FE reference data, study 1

`study1/generators/` holds the deck generators that produced the solved study-1 batch (tag `archive/laptop-study`, unchanged). They rebuild every train, validation, test and contact-study design in `conf/index.csv` with its recorded parameters. The out-of-range designs are refused by the range check.

Do not use the generators in the archived `crashbench` package for study 1. They differ from the solved batch:

| Example | `crashbench` package | Solved batch |
|---|---|---|
| E09 | tray rim at -55 mm, 8 mm between floor and module | rim at -60 mm, 12 mm |
| E02 | fixed 65.05 ms end time | end time grows with gauge and angle |

## Maxima

`study1/run_tmax.py` solves designs with OpenCourant and requests TMAX, the maximum over all solver cycles, so a reported maximum does not depend on the output step. The TMAX cards have to be in the engine file before the starter runs. Added later, the engine reports no error and writes zeros.

`study1/quantities.py` defines the compared maximum of each example once, for FE and for the models: largest displacement magnitude over a fixed node set.

| Example | Node set |
|---|---|
| E01, E02, E05, E06 | struck edge |
| E03 | mid-span section |
| E04 | plate |
| E07 | bumper |
| E08 | inner panel |
| E09 | both modules |
| E10 | cross member (the dash panel stays below 0.3 mm in 6 of 7 test designs) |

`tools/review36/fine36.py` scores the 0.5 ms output next to the frozen 2 ms score and compares the predicted maximum with the TMAX value.

## Known limits

- E03 ends at 10.05 ms. In 53 of 142 designs (43 train, 6 validation, 4 test) the impactor is still moving, so their maximum is the maximum up to 10 ms.
- E02 has a clamped edge and no floor. In strongly crushed designs folds pass below the clamped plane.
