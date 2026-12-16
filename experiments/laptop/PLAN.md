# Laptop training plan (after FE batch finishes)
Settings: laptop_specialist.yaml (crashbench 632aeea, patience 8, min_delta 1%, caps).
1. meshgraphnet_ar first on E01 E05 E06 E07 E02 E03 (not in Kaggle r1); measure throughput.
2. Throughput for crashtral_m, geotransolver, figconvunet; then train them on E03, E04, E08, E09, E10 first.
3. When G:/내 드라이브/crashtral-study/runs_r1/DONE exists: skip r1 pairs that converged;
   unconverged r1 pairs: copy last.pt and continue with --resume auto.
Check >= 4.5 GB VRAM free before each start; never close other apps.
