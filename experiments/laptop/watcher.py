"""Deterministic laptop training watcher (see HANDOFF.md).

Waits for the FE batch to finish, then runs the laptop training queue step by
step. Each step is one crashbench command; a finished step writes
state/<step>.done so a restart continues where it stopped. Codex is called only
in read-only mode to diagnose a step that failed twice. The watcher never stops
other processes: when the GPU is busy it logs the holders and waits.
"""
from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

STUDY = Path(__file__).resolve().parents[2]
LAPTOP = STUDY / "experiments" / "laptop"
STATE = LAPTOP / "state"
RUNS = LAPTOP / "runs"
LOG = STUDY / "logs" / "handoff_watch.log"
CRASHBENCH = Path(r"C:\SourceCodes\crashbench-public")
PY = STUDY / ".venv" / "Scripts" / "python.exe"
DRIVE = Path(r"G:\내 드라이브\crashtral-study")
DATA_DONE = DRIVE / "data_v1" / "DONE"
R1 = DRIVE / "runs_r1"
BATCH_PID = STUDY / "logs" / "batch_pid.txt"
CONFIG = LAPTOP / "laptop_specialist.yaml"
MIN_VRAM_MIB = 4608
MIN_RAM_GIB = 3.0
POLL_S = 600
CODEX_MODEL = "gpt-6.3-astra"  # Astra6.3, the model taking over (HANDOFF.md)
HEAVY = ["crashtral_m", "geotransolver", "figconvunet"]
R1_MODELS = ["crashtral_s", "crashtral_m", "transolver", "geotransolver", "figconvunet"]
R1_EXAMPLES = ["E01", "E05", "E06", "E07", "E02"]


CURRENT = {"step": "starting", "why": ""}
STATUS = DRIVE / "STATUS_laptop.md"
SIMS = STUDY / "sims"


def batch_table() -> list[str]:
    plan = {}
    with (SIMS / "batch_plan.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            plan[row["example"]] = plan.get(row["example"], 0) + 1
    last = {}
    with (SIMS / "batch_progress.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            last[row["run_id"]] = row
    lines = ["| 예제 | 계획 | 완료 | 실패 | 남음 | DONE |", "|---|---|---|---|---|---|"]
    for example, planned in sorted(plan.items()):
        rows = [r for r in last.values() if r["example"] == example]
        ok = sum(r["status"] in ("ok", "skipped") for r in rows)
        bad = sum(r["status"] == "failed" for r in rows)
        code = example[:3]
        mark = "O" if (DRIVE / "data_v1" / f"DONE_{code}").is_file() else "-"
        lines.append(f"| {code} | {planned} | {ok} | {bad} | {max(planned - ok - bad, 0)} | {mark} |")
    return lines


def training_line() -> str:
    metrics = sorted(RUNS.glob("*/metrics.jsonl"), key=lambda f: f.stat().st_mtime)
    if not metrics:
        return "학습 기록 없음"
    epoch, val = None, None
    for line in metrics[-1].read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        epoch = entry.get("epoch", epoch)
        val = entry.get("val_loss", entry.get("val_rollout_loss", val))
    return f"최근 런 {metrics[-1].parent.name}: epoch {epoch}, val loss {val}"


def write_status() -> None:
    free, apps = gpu_free()
    tail = LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-15:] if LOG.is_file() else []
    body = [f"# 노트북 상태 ({datetime.now():%Y-%m-%d %H:%M} KST)", "", "## FE 해석 배치", "",
            *batch_table(), "", f"최종 DONE: {'있음' if DATA_DONE.is_file() else '없음'}", "",
            "## 학습", "", f"현재 단계: {CURRENT['step']} {CURRENT['why']}", "", training_line(),
            f"완료 단계 {len(list(STATE.glob('*.done')))}개, 실패 단계 {len(list(STATE.glob('*.failed')))}개", "",
            "## 자원", "", f"VRAM 여유 {free} MiB, RAM 여유 {ram_free_gib():.1f} GiB, GPU 앱: {apps or '없음'}", "",
            "## 감시 로그 (최근 15줄)", "", "```", *tail, "```", ""]
    temp = STATUS.with_suffix(".tmp")
    temp.write_text("\n".join(body), encoding="utf-8")
    os.replace(temp, STATUS)


def status_loop() -> None:
    while True:
        try:
            write_status()
        except Exception as exc:  # status must never stop the watcher
            log(f"status write failed: {exc}")
        time.sleep(POLL_S)


def log(message: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def pid_alive(pid: str) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True,
                         text=True, errors="replace").stdout
    return pid in out


def batch_finished() -> bool:
    pid = BATCH_PID.read_text().strip() if BATCH_PID.is_file() else ""
    return DATA_DONE.is_file() and not (pid and pid_alive(pid))


def gpu_free() -> tuple[int, str]:
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip().splitlines()
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                           "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return (int(q[0]) if q else 0), apps.replace("\n", "; ")


def ram_free_gib() -> float:
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
                         capture_output=True, text=True).stdout.strip()
    return int(out) / 2**20 if out.isdigit() else 0.0


def crashbench(*args: str) -> list[str]:
    return [str(PY), "-B", "-m", "crashbench", *args]


def sweep(models: list[str], examples: list[str]) -> list[str]:
    return crashbench("sweep", "specialist", "--config", str(CONFIG), "--models", *models,
                      "--examples", *examples, "--jobs-per-gpu", "1", "--device", "cuda:0",
                      "--data-root", str(STUDY / "data"), "--output-dir", str(RUNS))


def bench(model: str) -> list[str]:
    return crashbench("bench", "--models", model, "--example", "E01", "--config", str(CONFIG),
                      "--steps", "200", "--device", "cuda:0", "--data-root", str(STUDY / "data"),
                      "--batch-size", "auto", "--vram-target-gb", "4.5", "--cache", "none",
                      "--num-workers", "0")


def queue() -> list[tuple[str, list[str]]]:
    """Fixed order from PLAN.md. r1 follow-up steps are inserted when runs_r1/DONE appears."""
    steps = [(f"bench_{m}", bench(m)) for m in ["meshgraphnet_ar", *HEAVY]]
    steps += [(f"mgn_ar_{e}", sweep(["meshgraphnet_ar"], [e]))
              for e in ["E01", "E05", "E06", "E07", "E02", "E03"]]
    steps += [(f"heavy_{e}", sweep(HEAVY, [e])) for e in ["E03", "E04", "E08", "E09", "E10"]]
    steps += [(f"mgn_ar_{e}", sweep(["meshgraphnet_ar"], [e])) for e in ["E04", "E08", "E09", "E10"]]
    return steps


@dataclass(frozen=True)
class R1Decision:
    example: str
    model: str
    epochs: int | None
    stopped_by: str
    action: str


def read_summary(path: Path) -> dict | list:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, (dict, list)) else {}


def r1_action(info: dict, reason: str, epochs: int | None, checkpoint: bool) -> str:
    # Older runs have only a stop reason. An explicit false must still win.
    converged = info.get("converged")
    if "converged" not in info:
        key = re.sub(r"[^a-z0-9]", "", reason.lower())
        if "earlystop" in key or "patience" in key:
            converged = True
        elif key.startswith(("epoch", "maxepoch", "time", "maxtime", "walltime",
                             "maxhour", "budget", "hourlimit", "maxstep")):
            converged = False
    if converged is True and epochs is not None:
        return "보고만 (15 미만)" if epochs < 15 else "건너뜀"
    if converged is False:
        return "재개" if checkpoint else "새로 학습"
    return "판정 보류"


def r1_decisions() -> list[R1Decision]:
    """Read-only plan shared by --once and the live queue."""
    summary = read_summary(R1 / "summary.json")
    rows = {(r.get("example"), r.get("model")): r for r in summary if isinstance(r, dict)}
    decisions = []
    for example in R1_EXAMPLES:
        for model in R1_MODELS:
            source = R1 / example / model
            run = read_summary(source / "run.json")
            row = rows.get((example, model), {})
            info = row | run if isinstance(run, dict) else row
            reason = str(info.get("stopped_by") or info.get("stop_reason") or info.get("termination_reason") or "-")
            count = info.get("epochs", info.get("epochs_trained", info.get("epoch")))
            epochs = int(count) if str(count).isdecimal() else None
            target = RUNS / f"{model}_specialist_{example}"
            checkpoint = (target / "last.pt").is_file() or (source / "last.pt").is_file()
            action = r1_action(info, reason, epochs, checkpoint)
            decisions.append(R1Decision(example, model, epochs, reason, action))
    return decisions


def r1_summary(decisions: list[R1Decision]) -> str:
    counts = Counter(item.action for item in decisions)
    resume, fresh = counts["재개"], counts["새로 학습"]
    short = counts["보고만 (15 미만)"]
    return (f"Kaggle 1차 {len(decisions)}개 조합: 수렴 {counts['건너뜀'] + short}건, "
            f"미수렴 {resume + fresh}건, 판정 보류 {counts['판정 보류']}건 "
            f"(15 epoch 미만 보고 {short}건, 재개 {resume}건, 새로 학습 {fresh}건)")


def r1_steps() -> list[tuple[str, list[str]]]:
    decisions = r1_decisions()
    log(r1_summary(decisions))
    steps = []
    for item in decisions:
        example, model = item.example, item.model
        if item.action == "건너뜀":
            continue
        if item.action not in ("재개", "새로 학습"):
            log(f"r1: {example} {model} {item.action} epochs={item.epochs} stopped_by={item.stopped_by}")
            continue
        source = R1 / example / model / "last.pt"
        target = RUNS / f"{model}_specialist_{example}" / "last.pt"
        if item.action == "재개":
            if not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                log(f"r1: copied last.pt for {model} {example}")
        else:
            log(f"r1: {example} {model} no last.pt, training from scratch (새로 학습)")
        steps.append((f"r1_{model}_{example}", sweep([model], [example])))
    return steps


def wait_resources() -> None:
    while True:
        free, apps = gpu_free()
        ram = ram_free_gib()
        if free >= MIN_VRAM_MIB and ram >= MIN_RAM_GIB:
            return
        CURRENT["why"] = "(자원 대기)"
        log(f"waiting: VRAM free {free} MiB (need {MIN_VRAM_MIB}), RAM free {ram:.1f} GiB "
            f"(need {MIN_RAM_GIB}); GPU apps: {apps or 'none'}. Not stopping anything.")
        time.sleep(POLL_S)


def diagnose(name: str, tail: str) -> None:
    prompt = (f"Read-only diagnosis. The laptop training step '{name}' in "
              f"{STUDY} failed twice (see HANDOFF.md). Last output:\n{tail[-4000:]}\n"
              "Explain the likely cause and the exact fix in Korean, in under 15 lines. "
              "Do not modify files or stop processes.")
    out = STUDY / "logs" / f"codex_diag_{name}.md"
    try:
        subprocess.run(["codex", "exec", "-m", CODEX_MODEL, "-s", "read-only", "--skip-git-repo-check", "-C", str(STUDY),
                        "-o", str(out), prompt], timeout=1800, capture_output=True)
        log(f"codex diagnosis written to {out}")
    except (OSError, subprocess.TimeoutExpired) as exc:
        log(f"codex diagnosis unavailable: {exc}")


def run_step(name: str, command: list[str]) -> None:
    done, failed = STATE / f"{name}.done", STATE / f"{name}.failed"
    if done.is_file() or failed.is_file():
        return
    out_dir = STUDY / "logs" / "laptop_train"
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONPATH=str(CRASHBENCH / "src"))
    for attempt in (1, 2):
        wait_resources()
        out = out_dir / f"{name}.log"
        CURRENT.update(step=name, why=f"(시도 {attempt})")
        log(f"start {name} (attempt {attempt}) -> {out}")
        started = time.time()
        with out.open("a", encoding="utf-8") as stream:
            code = subprocess.run(command, cwd=CRASHBENCH, env=env, stdout=stream,
                                  stderr=subprocess.STDOUT).returncode
        hours = (time.time() - started) / 3600
        if code == 0:
            done.write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S} {hours:.2f} h\n", encoding="utf-8")
            log(f"done {name} in {hours:.2f} h")
            return
        tail = out.read_text(encoding="utf-8", errors="replace")[-6000:]
        log(f"FAILED {name} exit {code} after {hours:.2f} h"
            + (" (CUDA OOM)" if "out of memory" in tail.lower() else ""))
        time.sleep(120)
    failed.write_text(tail, encoding="utf-8")
    diagnose(name, tail)


def main() -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    (STUDY / "logs" / "handoff_watch.pid").write_text(str(os.getpid()))
    log(f"watcher started pid {os.getpid()}")
    CURRENT.update(step="FE 배치 종료 대기", why="")
    threading.Thread(target=status_loop, daemon=True).start()
    while not batch_finished():
        log("waiting for FE batch: data_v1/DONE missing or batch process still running")
        time.sleep(POLL_S)
    log("FE batch finished")
    CURRENT.update(step="학습 시작 준비", why="")
    pending = queue()
    r1_added = False
    while pending or not r1_added:
        if not r1_added and (R1 / "DONE").is_file():
            r1_added = True
            pending = r1_steps() + pending
        if pending:
            name, command = pending.pop(0)
            run_step(name, command)
        elif not r1_added:
            log("queue empty; waiting for runs_r1/DONE")
            CURRENT.update(step="runs_r1/DONE 대기", why="")
            while not (R1 / "DONE").is_file():
                time.sleep(POLL_S)
    CURRENT.update(step="모든 단계 완료", why="")
    write_status()
    log("all laptop steps finished; see logs/laptop_train and experiments/laptop/runs")


if __name__ == "__main__":
    if "--once" in sys.argv:
        r1_done = (R1 / "DONE").is_file()
        # The GPU process list may contain full user paths.
        free, _ = gpu_free()
        log(f"check: batch_finished={batch_finished()} vram_free={free} MiB ram={ram_free_gib():.1f} GiB "
            f"r1_done={r1_done} steps={len(queue())}")
        if r1_done:
            decisions = r1_decisions()
            print(r1_summary(decisions))
            print("| 예제 | 모델 | epoch | stopped_by | 판정 |")
            print("|---|---|---:|---|---|")
            for item in decisions:
                count = item.epochs if item.epochs is not None else "-"
                print(f"| {item.example} | {item.model} | {count} | {item.stopped_by} | {item.action} |")
    else:
        main()
