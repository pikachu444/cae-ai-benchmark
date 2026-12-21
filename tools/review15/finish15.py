"""One-shot local scorer. Never submit jobs, call a trainer or replace the Drive publisher."""
import subprocess
import sys
import time
from pathlib import Path
from context import V, sha, rd, dump, now, commit
from report15 import OUT, EX, KEYS, publish

HERE = Path(__file__).resolve().parent


def refresh(complete):
    subprocess.run([sys.executable, "-B", str(HERE / "score.py"),
                    "--complete" if complete else "--partial"], check=True, cwd=V)
    dest = OUT / ("scored" if complete else "partial")
    publish(dest)
    return rd(dest / "receipt.json")["certified"]


def verify_delivery():
    expected = [V / f"out/status00-!0015{suffix}.md" for suffix in ("", "pc")]
    assert sha(expected[0]) == rd(OUT / "scored/status_receipt.json")["sha"]
    remote = "gdrive:crashtral-study/CAE-AI-Benchmark/STATUS.md"
    for _ in range(20):
        local = (V / "out/STATUS.md").read_text()
        if all(p.read_text().strip() in local for p in expected):
            try:
                response = subprocess.check_output(["rclone", "cat", remote], timeout=50).decode()
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                response = ""
            if all(p.read_text().strip() in response for p in expected):
                dump(OUT / "scored/drive_verified.json", dict(
                    remote=remote, at=now(), commit=commit(), script=sha(__file__),
                    matched={p.name: sha(p) for p in expected},
                ))
                print(now(), "both STATUS sections verified", flush=True)
                return
        time.sleep(20)
    raise RuntimeError("STATUS delivery not yet verified")


def run():
    assert __debug__
    seen = rd(OUT / "partial/receipt.json")["certified"]
    while True:
        done = sum((OUT / "fields" / f"p1_dynamic-{m}-{e}-s41/receipt.json").exists()
                   for e in EX for m in KEYS)
        if done == 21:
            assert refresh(True) == 21
            verify_delivery()
            return
        if done > seen:
            seen = refresh(False)
        if not any(subprocess.run(["tmux", "has-session", "-t", f"=cae-v2-{key}15"],
                                  stderr=subprocess.DEVNULL).returncode == 0
                   for key in ("a", "b", "geo")):
            if done < 21:
                raise RuntimeError(f"check incomplete validation with {done}/21 receipts")
        time.sleep(25)


if __name__ == "__main__":
    run()
