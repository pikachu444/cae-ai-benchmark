# Final evaluation of the 24,000-update models

Status: prepared, not run. The rules in `RULES.md` are a proposal until the owner confirms them, and no test design has been read for these models.

| File | Purpose |
|---|---|
| `RULES.md` | Which models, checkpoints, designs and error measures are used, fixed before any test score exists |
| `evaluate42.py` | Scores one run from its last checkpoint. `validation` repeats the recorded validation errors, `test` needs `release.json` |
| `pack_test42.py` | Converts designs with the functions that packed the training data. `try` compares validation designs tensor by tensor, `test` needs `approval.json` |
| `summary42.py` | Tables per example, E10 with and without E10_0069, study 2 by group |

Environment: `FINAL42_CODE` (training code as pinned in the run's `application.json`), `CAE_STUDY` (study folder with its `out/`), `CAE_REPO` (this repository, for `fe/gate.py`), `FINAL42_WORK` (private folder for approval, packed designs and release). Data, checkpoints and scores stay outside the repository.

Checked so far on validation designs: 44 of the 102 runs repeat their recorded errors (mean error within 0.0005 percentage points, CPU against GPU), and all 15 examples are packed identically. The other 58 runs are still to be checked.

Tests: `python -m pytest -q tools/final42`.
