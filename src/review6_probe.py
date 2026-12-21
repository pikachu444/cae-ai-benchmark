"""§3.3, Appendix E. Paired three-vs-five term diagnostic on CPU. No submission or full study."""

import copy
import json
import time
import random
from statistics import mean
import torch
from context import V, sha, rd, record, dump, table, now
from review6_data import ROOT, CACHE, restore, route_path
from crashtral.armadillo.config import load, DEFAULT
from crashtral.armadillo.adapter import deformable_route
from crashtral.armadillo.fields import augment, regular_frames, body
from crashtral.armadillo.objective import losses
from crashtral_adapter import Armadillo
from crashtral.armadillo.optim import make_optim
from crashtral.armadillo.trial import queries, step_batch, validate

OUTPUT = ROOT / "paired"
STATUS = V / "out/status40.md"


class Pair:
    """Appendix E. Each example receives two isolated models with paired minibatches."""

    def __init__(self, example, config):
        """Table 6. Copy one initial state before constructing independent optimizers."""
        self.example = example
        self.config = config
        self.study = config["audit"]
        self.train, self.validation, self.stats = restore(example, config)
        torch.manual_seed(self.study["seed"])
        self.rng = random.Random(self.study["seed"])
        initial = Armadillo(config)
        self.models = dict(three=initial, five=copy.deepcopy(initial))
        self.optimizers = {name: make_optim(model, config) for name, model in self.models.items()}
        self.weights = dict(
            three={
                key: (0.0 if key in self.study["control_disable"] else value)
                for key, value in config["loss"].items()
            },
            five=config["loss"],
        )
        self.pool = queries(self.train, config)
        self.remaining = []
        self.routes = {}
        self.metrics = []
        self.folder = OUTPUT / example
        self.folder.mkdir()
        self.step = 0
        self.seconds = 0.0

    def route_for(self, mesh):
        """Appendix A.2. Reuse geometry only. No train or validation labels are cached."""
        if mesh.key not in self.routes:
            route = torch.load(route_path(mesh), weights_only=True, map_location="cpu")
            self.routes[mesh.key] = deformable_route(mesh, route, self.config)
        return self.routes[mesh.key]

    @torch.no_grad()
    def finite_check(self):
        """Appendix A.1. One mid-trajectory field on every validation case as a numerical gate."""
        rows = []
        for index, case in enumerate(self.validation.runs):
            allowed = torch.where(regular_frames(self.validation.times(index), self.config))[0]
            sample = self.validation.sample(index, int(allowed[len(allowed) // 2]))
            route = self.route_for(sample.mesh)
            normalized = self.models["five"](sample, self.stats, route)
            _, terms = losses(sample, normalized, self.stats, route)
            if not all(torch.isfinite(value).all() for value in normalized.values()):
                raise ValueError("nonfinite")
            rows.append(
                dict(
                    case=case.run_id,
                    time_ms=float(sample.time),
                    nodes=int(body(sample.mesh, self.config).sum()),
                    connectors=len(sample.mesh.pairs),
                    patches=len(route["patch_part"]),
                    **{key: float(value) for key, value in terms.items()},
                )
            )
        table(self.folder / "preflight.csv", rows)

    def advance(self):
        """Table 6. Exactly one update in each arm using the same four augmented physical samples."""
        start = time.perf_counter()
        batch = []
        for _ in range(self.study["batch"]):
            if not self.remaining:
                self.remaining = self.pool.copy()
                self.rng.shuffle(self.remaining)
            index, frame = self.remaining.pop()
            sample = self.train.sample(index, frame)
            augmented, rotation = augment(sample, self.rng, self.example, self.config)
            batch.append((augmented, self.route_for(sample.mesh), rotation))
        reports = {}
        for name, model in self.models.items():
            reports[name] = step_batch(
                model,
                self.optimizers[name],
                batch,
                self.stats,
                self.weights[name],
                self.step + 1,
                self.study["updates"],
            )
        self.seconds += time.perf_counter() - start
        self.step += 1
        with (self.folder / "paired.jsonl").open("a") as stream:
            print(
                json.dumps(
                    dict(step=self.step, utc=now(), train_s=self.seconds, **reports), allow_nan=False
                ),
                file=stream,
            )
        if self.step % self.study["checkpoint_every"] == 0:
            self.save()
        if self.step % self.study["validate_every"] == 0 or self.step == self.study["updates"]:
            cases = validate(self.models, self.validation, self.stats, self.route_for)
            table(self.folder / f"val_{self.step}.csv", cases)
            for name in self.models:
                group = [case for case in cases if case["arm"] == name]
                self.metrics.append(
                    dict(
                        step=self.step,
                        arm=name,
                        n=len(group),
                        frames=sum(case["frames"] for case in group),
                        relative_pct=mean(row["relative_pct"] for row in group),
                        rmse_mm=mean(row["rmse_mm"] for row in group),
                    )
                )
            table(self.folder / "validation.csv", self.metrics)

    def save(self):
        """Appendix D. Store both model and optimizer states and query order, no automatic restarts."""
        state = dict(
            step=self.step,
            seconds=self.seconds,
            run=sha(OUTPUT / "run.json"),
            rng=self.rng.getstate(),
            torch_rng=torch.get_rng_state(),
            remaining=self.remaining,
            models={name: model.state_dict() for name, model in self.models.items()},
            optimizers={
                name: [opt.state_dict() for opt in opts] for name, opts in self.optimizers.items()
            },
        )
        temporary = self.folder / "writing.pt"
        torch.save(state, temporary)
        temporary.replace(self.folder / "last.pt")


def status(pairs, label):
    """Appendix E. Publish only the paired diagnostic scope, never a test ranking."""
    summary = [
        f"### Crashtral-lite 독립 재검수 · {label}",
        "- 1차 v2 진단 전용. Oracle CPU, lite-5M, 배치 4, 시드 41. 두 조건에서 같은 설계·시점·증강을 사용합니다.",
        "- 갱신 횟수는 각 조건 기준입니다. 400회마다 전체 검증 설계의 정규 시점을 사용합니다. 독립 시험과 본학습은 보류 중입니다.",
    ]
    for pair in pairs:
        entry = f"- {pair.example} 3항·5항 각각 {pair.step}/1600회"
        if pair.metrics:
            entry += f" · 검증 {pair.metrics[-1]['step']}회, 변형체 케이스 평균 상대 L2 " + " / ".join(
                f"{point['relative_pct']:.3f}%" for point in pair.metrics[-2:]
            )
        summary.append(entry)
    summary.append("- 근거는 Phase01/v2/out/review6/paired/ 아래의 실행 기록과 검증 CSV입니다.")
    temporary = STATUS.with_suffix(".partial")
    temporary.write_text("\n".join(summary) + "\n")
    temporary.replace(STATUS)
    print(
        now(), label, [(pair.example, pair.step, round(pair.seconds, 2)) for pair in pairs], flush=True
    )


def main():
    """Appendix E. Restrict the signed-off comparison to the three named examples and one seed."""
    config = load()
    study = config["audit"]
    if (
        study["examples"] != ["E03", "E04", "E08"]
        or study["preset"] != config["name"]
        or config["name"] != "lite-5M"
        or study["device"] != "cpu"
        or study["test_access"]
        or study["updates"] != 1600
        or study["batch"] != 4
        or study["seed"] != 41
        or config["optimizer"]["precision"] != "fp32"
    ):
        raise ValueError("outside CPU validation authorization")
    if not rd(V / "conf/protocol_v3.json").get("hold", False):
        raise ValueError("full study must be held")
    if rd(CACHE / "ready.json")["input_run"] != sha(CACHE / "run.json"):
        raise ValueError("input did not finish")
    record(
        OUTPUT,
        dict(
            resolved=config,
            config_file=sha(DEFAULT),
            cache=sha(CACHE / "run.json"),
            torch=str(torch.__version__),
            cases={example: sha(CACHE / (example + ".json")) for example in study["examples"]},
        ),
    )
    pairs = []
    try:
        for example in study["examples"]:
            pair = Pair(example, config)
            pair.finite_check()
            pairs.append(pair)
        status(pairs, "44건 수치 점검 통과")
        for step in range(1, study["updates"] + 1):
            for pair in pairs:
                pair.advance()
            if step == 1 or step % study["log_every"] == 0:
                status(pairs, "검증 진행")
        dump(OUTPUT / "complete.json", {pair.example: pair.metrics for pair in pairs})
        status(pairs, "동일 예산 대조 종료")
    except BaseException:
        status(pairs, "진단 중단 · 로그 확인 필요")
        raise


if __name__ == "__main__":
    main()
