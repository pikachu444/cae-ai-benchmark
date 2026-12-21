"""Review 7. Shared fixed optimizer budget, three training rates, latched stop, no autonomous dispatch."""

from dataclasses import dataclass
from statistics import mean
import hashlib, json, math, os, time
from control7 import Control, PrivateFlag

PILOT_EXAMPLES = ("E03", "E07", "E10")


def json_sha(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def budget(policy, model, pilot=False):
    plan = policy["calibration"]
    total = plan["fixed_update_count"]
    batch = plan["fixed_batch_by_model"].get(model)
    if not isinstance(total, int) or total <= 0 or total % 10 or not isinstance(batch, int) or batch < 1:
        raise ValueError("N or model batch has not been fixed")
    return (total // 10 if pilot else total), batch


def select_rate(scores, grid):
    """Use only the nine final pilot validation observations. All are normalized within the example."""
    if (
        set(scores) != set(PILOT_EXAMPLES)
        or len(grid) != 3
        or len(set(grid)) != 3
        or not all(math.isfinite(r) and r > 0 for r in grid)
    ):
        raise ValueError("expected three pilots with three positive rates")
    for by_rate in scores.values():
        if set(by_rate) != set(grid) or not all(
            math.isfinite(value) and value > 0 for value in by_rate.values()
        ):
            raise ValueError("incomplete or nonfinite validation grid")
    return min(
        grid, key=lambda rate: (mean(math.log(s[rate] / min(s.values())) for s in scores.values()), rate)
    )


@dataclass
class Progress:
    """Patience describes a plateau at N. It never shortens an execution."""

    warmup: int
    window: int
    threshold_fraction: float
    best: float = math.inf
    anchor: float = math.inf
    stale: int = 0
    observed: int = 0
    best_step: int = 0

    def observe(self, step, score):
        if not math.isfinite(score) or score < 0:
            raise ValueError("invalid validation")
        if score < self.best:
            self.best, self.best_step = score, step
        if step <= self.warmup:
            return
        self.observed += 1
        if score < self.anchor * (1 - self.threshold_fraction):
            self.anchor, self.stale = score, 0
        else:
            self.stale += 1

    def status(self):
        if self.observed <= self.window:
            return "insufficient_history"
        return "plateau_observed" if self.stale >= self.window else "no_plateau_at_N"


def require_authorized(policy, model, stage, *, kaggle, verified_stop=None):
    grants = policy["approval"]
    if stage not in ("pilot", "main", "cpu_stop", "timing"):
        raise ValueError("unknown role")
    if kaggle and stage == "cpu_stop" and not grants["kaggle_cpu"]:
        raise PermissionError("CPU approval pending")
    if kaggle and stage != "cpu_stop":
        if not grants["kaggle_gpu"] or not grants["kaggle_stop_proven"] or not verified_stop:
            raise PermissionError("no GPU before private Kaggle CPU stop evidence and approval")
        if (
            verified_stop.get("origin") != "kaggle_cpu"
            or verified_stop.get("reason") != "operator_stop"
            or not verified_stop.get("externally_verified")
            or not verified_stop.get("run_id")
            or not verified_stop.get("session")
            or not verified_stop.get("artifact_sha256")
        ):
            raise PermissionError("not verified on Kaggle")
    if stage != "cpu_stop" and model not in policy.get("audit_complete", []):
        raise PermissionError("unfinished audit")
    if stage in ("pilot", "main"):
        if not grants["full_training"] or not grants.get("release_id"):
            raise PermissionError("leader release pending")
        budget(policy, model, stage == "pilot")


def remote_control(folder, plan, commit, read_credentials):
    """Log launch identifiers before accessing runtime credentials or setting up any accelerator."""
    control = Control(
        folder, plan["run_id"], commit, json_sha(plan), plan["stop_every"], plan.get("version")
    )
    try:
        control.reader = PrivateFlag(*read_credentials())
    except Exception as error:
        control.stop("flag_setup_" + type(error).__name__, 0)
    return control


def fixed_updates(control, total, update, validate, save, patience, *, clock=time.monotonic):
    """One call to update must perform exactly one optimizer update. Save is provided by the model adapter."""
    if (
        total < 1
        or patience["check_every"] < 1
        or patience["window"] < 1
        or patience["stop"] is not False
    ):
        raise ValueError("invalid fixed budget")
    state = Progress(**{key: patience[key] for key in ("warmup", "window", "threshold_fraction")})
    completed = 0
    last = None
    start = clock()
    for step in range(1, total + 1):
        if not control.allow(completed):
            break
        if update(step) is not True:
            raise RuntimeError("optimizer skipped a step, aborting unequal budget")
        completed = step
        if step == total or step % patience["check_every"] == 0:
            if not control.allow(step, force=True):
                break
            last = float(validate(step))
            state.observe(step, last)
            control.emit(
                dict(
                    event="validation", step=step, metric=last, stale=state.stale, plateau=state.status()
                )
            )
    stopped = control.stopped is not None
    if not stopped and (completed != total or last is None):
        raise RuntimeError("unaccounted endpoint")
    result = dict(
        run_id=control.run_id,
        session=control.session,
        steps=completed,
        budget=total,
        reason=control.stopped if stopped else "fixed_budget",
        convergence=state.status() if not stopped else "interrupted",
        last_validation=last,
        best_step=state.best_step,
        stale=state.stale,
        seconds=clock() - start,
    )
    save(result)
    temp = control.folder / "termination.tmp"
    temp.write_text(json.dumps(result, allow_nan=False))
    os.replace(temp, control.folder / "termination.json")
    control.emit(dict(event="exit", **result))
    return result


def guarded_run(directory, policy, plan, commit, credentials, adapter_factory, *, kaggle, proof=None):
    """Shared entry point. For an external launch check release and remote state before model allocation."""
    stage, model = plan["stage"], plan["model"]
    require_authorized(policy, model, stage, kaggle=kaggle, verified_stop=proof)
    if stage in ("main", "pilot"):
        total, batch = budget(policy, model, stage == "pilot")
        if stage == "pilot" and plan["example"] not in PILOT_EXAMPLES:
            raise ValueError("unexpected pilot case")
        if stage == "main" and plan["rate"] != policy["selected_rates"][model]:
            raise ValueError("rate is not frozen")
    elif stage == "timing":
        settings = policy["calibration"]
        total = settings["step_warmups"] + settings["step_measurements"]
        batch = settings["time_probe_batch"]
    else:
        if model != "synthetic_counter":
            raise ValueError("only a counter in the CPU rehearsal")
        total, batch = 50, 1
    config = {
        **plan,
        "policy_sha256": json_sha(policy),
        "stop_every": policy["stop"]["poll_every_updates"],
        "total": total,
        "batch": batch,
    }
    control = remote_control(directory, config, commit, credentials)
    if control.allow(0, force=True):
        update, validate, save = adapter_factory(batch, total)
    else:
        # No model or accelerator is allocated in this branch.
        update = validate = None
        save = lambda result: None
    return fixed_updates(control, total, update, validate, save, policy["patience"])
