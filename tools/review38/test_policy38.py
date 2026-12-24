import ast
from copy import deepcopy
from pathlib import Path

import pytest
from policy38 import (
    DIRECT,
    HOLD,
    ORDER,
    RATES,
    STREAMS,
    attach,
    choose,
    dynamic,
    hold,
    quiet,
    release,
    replace,
    retire,
    unfinished,
)

MODELS = [*RATES, "geotransolver", "lite-5M", "lite-29M"]


def roster():
    plan = {}
    for model in MODELS:
        for ex in (*ORDER, "E8", "E9", "09"):
            track = "p2_collision" if ex in ("01", "02") else "p1_dynamic"
            if ex in ("E8", "E9", "09"):
                if model == "meshgraphnet_ar":
                    continue
                track = "p2_phone" if ex == "09" else "p1_static"
            k = f"r16-{track}-{model}-{ex}-s41"
            plan[k] = dict(
                id=k,
                model=model,
                ex=ex,
                track=track,
                role="main",
                rate=RATES.get(model, 6e-4),
                seed=41,
                updates=8000,
                batch=1,
            )
    return plan


def book():
    jobs = {k: dict(owner="pc", stage="reserved", spec=s) for k, s in roster().items()}
    return dict(jobs=jobs, model_hold={}, held=[])


def key(model, ex):
    return next(k for k, s in roster().items() if (s["model"], s["ex"]) == (model, ex))


def finish(q, model, ex, stage="verified"):
    q["jobs"][key(model, ex)].update(stage=stage, run_id=ex, score=dict(case_pct=5.0))


def application():
    plan = roster()
    scaled = [k for k, s in plan.items() if s["model"] in DIRECT and s["track"][-1] == "c"]
    return dict(jobs=plan, selection29=dict(jobs=deepcopy(plan), scaled=scaled))


def test_only_the_dynamic_jobs_of_one_model_get_new_ids():
    app = application()
    before = deepcopy(app)
    new, links = replace(app, "transolver")
    assert app == before
    assert len(roster()) == len(new["jobs"]) == 102 and len(links) == 12
    for k, s in before["jobs"].items():
        n = links.get(k, k)
        assert new["jobs"][n] == dict(s, id=n)
        assert (k in links) == (s["model"] == "transolver" and s["ex"] in ORDER)
    assert new["selection29"]["jobs"] == new["jobs"]
    assert set(new["selection29"]["scaled"]) <= set(new["jobs"])


def test_changed_rate_is_refused():
    app = application()
    for part in (app["jobs"], app["selection29"]["jobs"]):
        part[key("figconvunet", "E07")]["rate"] = 1e-3
    with pytest.raises(ValueError):
        replace(app, "figconvunet")


def test_numbers_are_checked():
    units = {ex: dict(solid=False, scale=0.4) for ex in ORDER}
    assert set(attach({}, "meshgraphnet", units, None)["output_units38"]) == set(ORDER)
    units["E09"]["scale"] = float("nan")
    with pytest.raises(ValueError):
        attach({}, "meshgraphnet", units, None)
    stats = {ex: dict(streams={k: [[0.0], [1.0]] for k in STREAMS}) for ex in ORDER}
    assert "statistics38" in attach({}, "meshgraphnet_ar", None, stats)
    del stats["E04"]["streams"]["world"]
    with pytest.raises(ValueError):
        attach({}, "meshgraphnet_ar", None, stats)


def test_queue_needs_no_torch():
    """The queue runs in an environment without torch, unlike these tests."""
    root = Path(__file__).resolve().parents[2]
    files = {}
    for f in (*(root / "tools").rglob("*.py"), *(root / "src").glob("*.py")):
        files.setdefault(f.stem, []).append(f)

    def reach(name, seen):
        for f in files.get(name, []):
            if f not in seen:
                seen.add(f)
                for n in ast.parse(f.read_text()).body:
                    names = [a.name for a in n.names] if isinstance(n, ast.Import) else []
                    if isinstance(n, ast.ImportFrom) and n.module:
                        names = [n.module]
                    for x in names:
                        assert x.split(".")[0] != "torch", f
                        reach(x.split(".")[0], seen)
        return seen

    assert root / "tools/review38/rollout38.py" in reach("cycles38", set())


@pytest.mark.parametrize("stage", ["measuring", "training", "profiled", "parked"])
@pytest.mark.parametrize("ex", ["E07", "E8"])
def test_running_job_is_not_interrupted(stage, ex):
    q = book()
    q["jobs"][key("transolver", ex)].update(stage=stage, run_id="1")
    before = deepcopy(q)
    assert not hold(q, "transolver", "now") and q == before
    assert hold(q, "meshgraphnet", "now")


def test_switch_keeps_results_and_frees_the_static_jobs():
    q = book()
    finish(q, "transolver", "E08")
    finish(q, "transolver", "E06", "investigate")
    q["model_hold"]["transolver"] = dict(id=key("transolver", "E06"), reason="above_matched_mean")
    q["jobs"][key("transolver", "E04")].update(stage="diagnose", reason="earlier hold")
    assert hold(q, "transolver", "now")
    assert q["model_hold"]["transolver"]["reason"] == HOLD and "transolver" in q["held"]
    assert q["output38"]["transolver"]["prior_hold"]["reason"] == "above_matched_mean"
    originals = deepcopy(dynamic(q["jobs"], "transolver"))
    others = {k: deepcopy(j) for k, j in q["jobs"].items() if k not in originals}
    retire(q, "transolver", originals)
    for k, old in originals.items():
        j = q["jobs"][k]
        if old.get("score"):
            assert j == old
        else:
            assert j["stage"] == "diagnose" and j["spec"] == old["spec"]
    assert {k: q["jobs"][k] for k in others} == others
    assert q["model_hold"] == {} and q["held"] == []
    assert q["jobs"][key("transolver", "E8")]["stage"] == "reserved" and quiet(q, "transolver")


def test_side_experiments_are_left_alone():
    q = book()
    spec = dict(q["jobs"][key("meshgraphnet_ar", "E08")]["spec"], id="r19-a", role="comparison")
    q["jobs"]["r19-a"] = dict(owner="oracle", stage="training", spec=spec, run_id="1")
    side = deepcopy(q["jobs"]["r19-a"])
    originals = deepcopy(dynamic(q["jobs"], "meshgraphnet_ar"))
    assert len(originals) == 12 and "r19-a" not in originals
    assert hold(q, "meshgraphnet_ar", "now")
    retire(q, "meshgraphnet_ar", originals)
    assert q["jobs"]["r19-a"] == side


def test_switch_needs_the_hold_and_unchanged_records():
    q = book()
    originals = deepcopy(dynamic(q["jobs"], "meshgraphnet_ar"))
    with pytest.raises(ValueError):
        retire(q, "meshgraphnet_ar", originals)
    hold(q, "meshgraphnet_ar", "now")
    q["jobs"][key("meshgraphnet_ar", "E03")]["stage"] = "measuring"
    with pytest.raises(ValueError):
        retire(q, "meshgraphnet_ar", originals)


def test_accuracy_finding_frees_the_model_and_stays_recorded():
    q = book()
    for model, reason in (
        ("lite-5M", "above_matched_mean"),
        ("lite-29M", "over_three_times_track_median"),
        ("geotransolver", "nonfinite"),
    ):
        finish(q, model, "E02", "investigate")
        q["model_hold"][model] = dict(id=key(model, "E02"), reason=reason)
    q["held"] = sorted(q["model_hold"])
    jobs = deepcopy(q["jobs"])
    assert sorted(release(q, "now")) == ["lite-29M", "lite-5M"]
    assert q["jobs"] == jobs and len(q["released38"]) == 2
    assert list(q["model_hold"]) == q["held"] == ["geotransolver"]
    assert release(q, "now") == []


def test_reservation_is_not_released():
    q = book()
    hold(q, "transolver", "now")
    assert release(q, "now") == [] and "transolver" in q["model_hold"]


def test_queue_passes_over_findings():
    jobs = {ex: dict(owner="pc", spec=dict(ex=ex), stage="reserved") for ex in ORDER}
    select = choose(ORDER)
    assert select({}, jobs, set(), 1) == ("measure", ["E08"])
    jobs["E08"]["stage"] = "profiled"
    assert select({}, jobs, set(), 1) == ("continue", ["E08"])
    jobs["E08"]["stage"] = "investigate"
    assert select({}, jobs, set(), 1) == ("measure", ["E09"])
    assert select({}, jobs, {"transolver"}, 1) == (None, [])
    q = dict(jobs=jobs, model_hold={})
    assert unfinished(q)
    for j in jobs.values():
        j["stage"] = "verified"
    assert select({}, jobs, set(), 1) == (None, []) and not unfinished(q)
    jobs["E07"]["stage"] = "training"
    with pytest.raises(ValueError):
        select({}, jobs, set(), 1)
