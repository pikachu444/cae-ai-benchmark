# Results of the tests after the main training

Displacement error against the FE solution on the validation designs, as percent / mm, averaged over the designs. Same seed (41) and learning rate as the main training. Every condition was trained once, so small differences are not conclusive. Test designs were not used.

## Number of updates

| Example | Model | 8,000 | 24,000 |
|---|---|---|---|
| E05 | Crashtral lite-5M | 14.37 / 1.439 | 12.72 / 1.304 |
| E05 | Transolver | 13.47 / 1.348 | 8.89 / 0.934 |
| E01 | Crashtral lite-5M | 6.38 / 0.946 | 5.27 / 0.749 |
| E01 | Transolver | 18.38 / 2.376 | 8.03 / 1.095 |

Transolver trained again with 8,000 updates gave the main result again on both examples. Lite-5M was still improving at 24,000.

## E05: thickness of the training designs (lite-5M)

| Training designs | Updates | All 13 | 6 designs up to 1.6 mm | 7 designs above 1.8 mm |
|---|---|---|---|---|
| 104, main | 8,000 | 14.37 / 1.439 | 11.27 / 1.599 | 17.03 / 1.301 |
| 104, 24 thick added and 24 thin left out | 8,000 | 12.11 / 1.259 | 10.70 / 1.527 | 13.31 / 1.029 |
| 128, 24 thick added | 8,000 | 12.63 / 1.316 | 11.29 / 1.614 | 13.78 / 1.061 |
| 104, main | 24,000 | 12.72 / 1.304 | 10.54 / 1.512 | 14.59 / 1.126 |

## E02: 12 more designs between 0 and 5 degrees

| Model | All 6, 40 designs | All 6, 52 designs | 2 below 3 degrees, 40 | 2 below 3 degrees, 52 | 4 from 5 degrees, 40 | 4 from 5 degrees, 52 |
|---|---|---|---|---|---|---|
| Crashtral lite-29M | 29.27 / 5.741 | 22.41 / 2.991 | 79.02 / 13.249 | 59.35 / 5.195 | 4.39 / 1.987 | 3.93 / 1.889 |
| Crashtral lite-5M | 46.10 / 6.025 | 28.73 / 3.665 | 130.41 / 14.558 | 78.98 / 7.663 | 3.95 / 1.759 | 3.60 / 1.666 |
| Transolver | 36.57 / 6.126 | 29.42 / 4.143 | 96.06 / 12.354 | 73.00 / 5.715 | 6.82 / 3.012 | 7.63 / 3.357 |
| FIGConvUNet | 30.48 / 5.573 | 31.26 / 5.900 | 81.36 / 12.147 | 82.11 / 12.345 | 5.05 / 2.286 | 5.83 / 2.678 |
| MeshGraphNet | 34.44 / 6.127 | 32.83 / 4.164 | 89.47 / 12.164 | 85.56 / 6.586 | 6.93 / 3.108 | 6.47 / 2.953 |
| GeoTransolver | 27.99 / 5.090 | 33.80 / 5.188 | 68.08 / 8.363 | 82.94 / 7.630 | 7.94 / 3.454 | 9.23 / 3.967 |
| MeshGraphNet-AR | 58.83 / 10.595 | 59.95 / 13.311 | 130.62 / 9.739 | 122.54 / 12.208 | 22.94 / 11.023 | 28.65 / 13.862 |

Below about 5 degrees the tube either crushes straight or bends over to the side. In the FE data the largest sideways displacement is 17 mm for validation design E02_0039 (2.1 degrees) and 108 mm for E02_0074 (2.6 degrees).
