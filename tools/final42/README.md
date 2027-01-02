# Final evaluation of the 24,000-update models

Status: finished on 2 January 2027. The owner confirmed the rules before any test design was read. All 102 models were scored once on 264 test designs, without an error or a repeated run. `RULES.md` is the text that was confirmed; its heading still says "proposal" because the scoring is pinned to the hash of that file.

Before the first score, `pack_test42.py` was changed to find two kinds of stored results: E09_0139, which was solved again after the archive was made, and the sealed phone results. Rules, design lists and formulas stayed the same, and 22 validation designs were packed identically with the changed file. No test record was longer than the training duration, so none was cut.

Of the study 1 test designs, 117 of 124 crash designs and all 80 static ones had been used on 18 December 2026 to score other models. The 60 study 2 designs had never been used. Every model was trained once, so the scores do not show how much a second training would change them.

| File | Purpose |
|---|---|
| `RULES.md` | Which models, checkpoints, designs and error measures are used, fixed before any test score exists |
| `evaluate42.py` | Scores one run from its last checkpoint. `validation` repeats the recorded validation errors, `test` needs `release.json` |
| `pack_test42.py` | Converts designs with the functions that packed the training data. `try` compares validation designs tensor by tensor, `test` needs `approval.json` |
| `summary42.py` | Tables per example, E10 with and without E10_0069, study 2 by group |

Environment: `FINAL42_CODE` (training code as pinned in the run's `application.json`), `CAE_STUDY` (study folder with its `out/`), `CAE_REPO` (this repository, for `fe/gate.py`), `FINAL42_WORK` (private folder for approval, packed designs and release). Data, checkpoints and scores stay outside the repository.

Checked on validation designs before the scoring: all 102 runs repeat their recorded errors (mean error within 0.0031 percentage points, CPU against GPU), and all 15 examples are packed identically.

Tests: `python -m pytest -q tools/final42`.
