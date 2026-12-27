"""Publish the verified 24,000-update runs as LONG42.json next to RESULTS.json on Drive.

    python long42_export.py             read, build and publish
    python long42_export.py --dry-run   build only

The runs belong to another program on the notebook. Only the small records in its folder `verified`
are read, each once, and nothing is written there. Files that the program keeps rewriting, such as
current.json, are left alone. If the notebook cannot be reached, the last results stay and only
`export_error` is filled. RESULTS.json is not touched.
"""

import json
import os
import re
import subprocess as sp
import sys
import tempfile
import time
from pathlib import Path

from results_export import OUT, RECEIPTS, clean, dump, kst, publish, rd

FOLDER = "CAE-Oracle/review20/long42/verified"
COPY = OUT / "long42"
TARGET = OUT / "LONG42.json"
LINE = re.compile(r"^-\S+\s.*?\s(\d+) (\w{3} +\d+ +[\d:]+) (long(?:39|42)-[\w.-]+-24k\.json)$")
PLATEAU = dict(plateau_observed=True, no_plateau_at_N=False)
PLANNED = 102


def sftp(text):
    done = sp.run(["sftp", "-oBatchMode=yes", "-oConnectTimeout=15", "-b", "-", os.environ["CAE_LAPTOP"]],
                  input=f"cd {FOLDER}\n{text}", capture_output=True, text=True, timeout=120)
    if done.returncode:
        raise RuntimeError("notebook not readable, code %d" % done.returncode)
    return done.stdout


def fetch():
    """Copy records that are new or have another size or date than at the last reading."""
    listed = {m[3]: m[1] + " " + m[2] for m in map(LINE.match, sftp("ls -ln\n").splitlines()) if m}
    COPY.mkdir(parents=True, exist_ok=True)
    book = COPY / "seen.txt"
    seen = json.loads(book.read_text()) if book.exists() else {}
    wanted = [n for n, stamp in listed.items() if seen.get(n) != stamp or not (COPY / n).exists()]
    if wanted:
        with tempfile.TemporaryDirectory(dir=COPY) as t:
            sftp(f"lcd {t}\n" + "".join(f"get {n}\n" for n in wanted))
            for n in wanted:
                json.loads((Path(t) / n).read_text())  # a half-written record is read next time
                os.replace(Path(t) / n, COPY / n)
    book.write_text(json.dumps(listed))
    return sorted(listed)


def row(r):
    if r["updates"] != 24000 or r["convergence"] not in PLATEAU:
        raise ValueError("unexpected record " + r["id"])
    base = rd(RECEIPTS / r["source"] / "result.json")
    return dict(
        run_id=r["id"],
        track=re.search(r"p[12]_[a-z]+", r["source"])[0],
        example=r["example"],
        model=r["model"],
        updates=r["updates"],
        val_rel_l2_pct=r["relative_pct"],
        val_rmse_mm=r["rmse_mm"],
        plateau=PLATEAU[r["convergence"]],
        best_step=r["best_step"],
        train_seconds=r["seconds"],
        finished_at=kst(r["ended"]),
        reused_from_update_count_test=r["reused"],
        at_8000=dict(run_id=r["source"], val_rel_l2_pct=base["relative_pct"], val_rmse_mm=base["rmse_mm"]),
    )


def build(names):
    rows = sorted((row(rd(COPY / n)) for n in names), key=lambda r: r["finished_at"])
    return dict(
        schema=1,
        generated_at=kst(time.time()),
        export_error=None,
        planned=PLANNED,
        verified=len(rows),
        definitions=dict(
            verified="Codex가 노트북 장부에 검산 완료로 적은 24,000회 학습 수. 이 내보내기가 다시 검산한 것은 아님",
            val_rel_l2_pct="검증 설계별 상대 L2의 평균(%). 독립 시험이 아님",
            val_rmse_mm="검증 설계별 RMSE의 평균(mm)",
            plateau="마지막까지 본 검증 오차의 개선 정체 여부. 완전한 수렴을 뜻하지 않음",
            finished_at="학습이 끝난 시각",
            at_8000="같은 자료와 설정으로 8,000회 학습한 본학습 결과",
            data="E02는 원래 40개, E05는 원래 104개 설계. 보강 자료가 아님"),
        rows=rows,
    )


def main(dry):
    try:
        new = build(fetch())
    except Exception as e:
        if not TARGET.exists():
            raise
        new = dict(rd(TARGET), export_error=dict(at=kst(time.time()), error=clean(e)))
    dump(OUT / "long42-dry.json" if dry else TARGET, new)
    if not dry:
        publish(TARGET, TARGET.name)
    print(kst(time.time()), "LONG42", new["verified"], "error:", new["export_error"], flush=True)
    return int(bool(new["export_error"]))


if __name__ == "__main__":
    assert sys.argv[1:] in ([], ["--dry-run"])
    sys.exit(main(bool(sys.argv[1:])))
