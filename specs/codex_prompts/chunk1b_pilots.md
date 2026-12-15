# Codex task — Step 1, chunk 1b: finish E01–E05 pilots

Context: chunk 1 code is committed (see `sims/CHANGELOG_chunk1.md`). The RAM launch threshold is now
configurable via env `CRASH_MIN_FREE_GB` (default 1.0 GiB; models are < 7k nodes and need far less).
The reviewer ran `sims/pilot.py E01 --corner mid --jobs 1`: normal termination, engine 52 s, but QC
failed while reading the time history:
`'utf-8' codec can't decode byte 0x8f in position 1373` (the T01 CSV / titles file is not UTF-8).

## Tasks
1. Fix time-history parsing (read the converter output in binary / latin-1 or cp949-safe way; never
   assume UTF-8 for solver files). Add a regression test using a copy of the E01_mid history.
2. Re-run QC for E01_mid without re-running the solver if the outputs are still valid.
3. Run all remaining E01–E05 pilots (`--jobs 2`, 4 threads each). Keep the RAM check.
4. Produce `reports/figures/<example>_pilot.png` for every example and fill `sims/pilot_summary.csv`.
5. Check the physical sanity list from `specs/codex_prompts/chunk1_E01-E05.md` for each example using
   the results (fold count / bending / hinge / dent / groove-initiated crush, energy conversion, force
   curve). If a pilot fails a gate or looks unphysical, fix the generator and rerun that example.
   Record findings and changes in `sims/CHANGELOG_chunk1.md`.
6. Report per example: nodes, elements, runtime per pilot, QC values, pass/fail, physics verdict,
   PNG path, and an estimate of mean runtime per run.

## Rules
Same hard rules as chunk 1: work only inside `C:\SourceCodes\crashtral-study`, no package installs,
do not touch processes you did not start, at most 2 solver runs at once. Do NOT run git commands that
write (`git add/commit`); the reviewer commits.
