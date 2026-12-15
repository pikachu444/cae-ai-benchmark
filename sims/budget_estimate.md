# Step 1 compute budget

**1,355 proposed runs take an estimated 9.53 hours at two concurrent jobs.**
Allowing 25% for scheduling, conversion overhead beyond the pilots and retries
brings the planning figure to **11.91 hours**. The full batch has not been started.

Each mean uses the three accepted low, mid and high values of `total_s` from
[pilot_summary.csv](pilot_summary.csv), including Starter, Engine, history and
VTK conversion. The projection uses unrounded means times the number of new runs,
divided by 7,200 seconds of combined work per wall hour. Each job uses four
threads. The 30 existing pilots and superseded attempts are excluded from the
proposed counts. Figures and dataset export are separate from solver timing.

| Example | Mean s | Main | Contact study | OOD | New runs | Wall h |
|---|---:|---:|---:|---:|---:|---:|
| E01 | 70.4 | 120 | 0 | 8 | 128 | 1.25 |
| E02 | 157.2 | 75 | 0 | 8 | 83 | 1.81 |
| E03 | 30.1 | 150 | 0 | 8 | 158 | 0.66 |
| E04 | 21.9 | 150 | 0 | 8 | 158 | 0.48 |
| E05 | 53.0 | 130 | 0 | 8 | 138 | 1.02 |
| E06 | 50.3 | 120 | 10 | 8 | 138 | 0.96 |
| E07 | 53.9 | 120 | 10 | 8 | 138 | 1.03 |
| E08 | 27.7 | 140 | 10 | 8 | 158 | 0.61 |
| E09 | 19.3 | 150 | 10 | 8 | 168 | 0.45 |
| E10 | 102.8 | 70 | 10 | 8 | 88 | 1.26 |
| **Total** | | **1,225** | **50** | **80** | **1,355** | **9.53** |

Use a fixed-seed Latin hypercube and an 80/10/10 split within each main set.
Stratify E07 by full width and 40% overlap. For each multipart assembly, tag
three friction levels (0.1, 0.2, 0.3) crossed with three assembly gaps plus
one extra placement as `contact_study`. Keep eight 10%-outside-range tests
per example separate from training. These are sampling proposals only.

## Limits and fallback

- **Storage is the immediate constraint.** The measured per-example mean size
  of a complete pilot directory projects to 108.1 GiB, versus about 74.9 GiB
  free at review. Excluding reproducible VTK copies gives 51.3 GiB before
  dataset export. For a future batch, convert and verify the dataset in
  bounded groups and budget retained files before scheduling the next group.
  Keeping all native and VTK files at 60 main runs per example plus the same
  extras would take about 64.6 GiB and 5.89 hours, with little space for export.
- **Timing has three samples per example.** Using the slowest observed corner
  for every run gives 11.08 hours with two workers. In particular, continuous
  angle sampling will favor the longer E02 inclined runs. Serial execution
  at the means would take 19.06 hours before retries. Keep both memory checks
  enabled and re-estimate from actual throughput if launches are deferred.
- If a revised forecast exceeds 24 hours, first trim E02 from 75 to 60 and
  E10 from 70 to 60, saving about 0.47 hours at two workers. Next trim E01
  to 90 and E05 to 100 for another 0.51 hours. Preserve the contact and OOD
  comparisons and the numerical gates. No solver cross-checks are included.
