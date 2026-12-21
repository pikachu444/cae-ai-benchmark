"""Leader endpoint, 400 updates of the original WSD. This does not change the optimizer or training data."""

from context import V, record, sha, rd, rows, dump, table, now
from review6_verify import verify, endpoint
import torch, json, math
from statistics import mean

ROOT = V / "out/review6"
PROBE = ROOT / "paired"
OUT = V / "out/review7/validation400"


def analyze(check_only=False):
    stop = rd(ROOT / "stop400/stopped.json")
    settings = rd(PROBE / "run.json")["config"]["resolved"]
    config = dict(
        run=sha(PROBE / "run.json"),
        stop=sha(ROOT / "stop400/stopped.json"),
        endpoint=400,
        windows=50,
        bootstrap=10000,
        seed=41,
        verifier=sha(V / "src/review6_verify.py"),
    )
    report = [
        "## 400회 학습 대조 · lite-5M",
        "",
        "시드 41, 유효 배치 4, 조건당 1,600표본입니다. 원래 1,600회 일정의 400번째 갱신에서 검증 후 종료했습니다. 30회 준비 뒤 아직 안정 구간이며 코사인 감쇠 구간에 진입하지 않았습니다. 수렴이나 독립 시험 결과로 해석하지 않습니다.",
        "",
        "|예제|검증 설계|시점 합계|3항 RMSE (mm)|5항 RMSE (mm)|3항 상대 L2 (%)|5항 상대 L2 (%)|5항−3항 (%p) [95% 구간]|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    trends = [
        "",
        "손실은 가중치를 곱하기 전의 무차원 값으로 첫 50회 평균 → 마지막 50회 평균입니다. 3항에서 잔차·상대변위는 값만 추적하며 최적화 가중치는 0입니다. 오른쪽 합계만 가중치를 적용했습니다.",
        "",
        "|예제|조건|변위|잔차|절점쌍|von Mises|소성변형률|가중 합|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    measures = []
    windows = []
    receipts = {}
    for example in settings["audit"]["examples"]:
        folder = PROBE / example
        proof = stop["proof"][example]
        assert proof["val_sha"] == sha(folder / "val_400.csv") and proof["summary_sha"] == sha(
            folder / "validation.csv"
        )
        assert torch.load(folder / "last.pt", weights_only=True, map_location="cpu")["step"] == 400
        verify(example, settings)
        ids = rd(ROOT / "input" / (example + ".json"))["val"]
        cases = rows(folder / "val_400.csv")
        results = endpoint(cases, ids, example)
        summaries = rows(folder / "validation.csv")
        assert len(summaries) == 2
        for row in summaries:
            assert int(row["step"]) == 400 and int(row["n"]) == len(ids)
            for point in results:
                assert abs(float(row[point["metric"]]) - point[row["arm"]]) < 1e-9
        measures.extend(results)
        relative, rmse = results
        count = summaries[0]["frames"]
        report.append(
            f"|{example}|{len(ids)}|{count}|{rmse['three']:.4f}|{rmse['five']:.4f}|"
            f"{relative['three']:.3f}|{relative['five']:.3f}|{relative['delta']:+.3f} [{relative['lo']:+.3f}, {relative['hi']:+.3f}]|"
        )
        records = [json.loads(line) for line in (folder / "paired.jsonl").read_text().splitlines()][:400]
        assert [row["step"] for row in records] == list(range(1, 401))
        for arm in ("three", "five"):
            sections = []
            for first in range(0, 400, 50):
                segment = [row[arm] for row in records[first : first + 50]]
                values = {
                    key: mean(row["components"][key] for row in segment) for key in settings["loss"]
                }
                values["weighted"] = mean(row["loss"] for row in segment)
                assert all(math.isfinite(value) for value in values.values())
                sections.append(values)
                windows.append(dict(example=example, arm=arm, begin=first + 1, end=first + 50, **values))
            text = "|".join(f"{sections[0][key]:.4g}→{sections[-1][key]:.4g}" for key in sections[0])
            trends.append(f"|{example}|{3 if arm == 'three' else 5}항|{text}|")
        receipts[example] = {
            name: sha(folder / name)
            for name in ("val_400.csv", "last.pt", "paired.jsonl", "validation.csv")
        }
    report += [
        "",
        "검증 설계별로 변형체 절점의 정규 시점 전체에서 성분별 RMSE와 변위 벡터 상대 L2를 산출한 뒤 설계 평균을 냈습니다. 차이는 같은 설계를 짝지어 10,000회 부트스트랩했습니다. 음수는 5항 쪽의 오차가 작은 경우입니다. 단일 시드이므로 시드 변동은 포함하지 않습니다.",
    ] + trends
    if check_only:
        from tempfile import TemporaryDirectory
        from pathlib import Path

        assert rd(OUT / "run.json")["config"] == {**config, "files": receipts}
        with TemporaryDirectory() as tmp:
            for name, data in (("validation", measures), ("terms", windows)):
                filename = name + ".csv"
                table(Path(tmp) / filename, data)
                assert sha(Path(tmp) / filename) == sha(OUT / filename) == rd(OUT / "checked.json")[name]
        assert (OUT / "result.md").read_text() == "\n".join(report) + "\n"
        print(
            "400 steps, 44 validation pairs, both checkpoint arms, bootstrap and all 48 loss windows verified"
        )
        return
    record(OUT, {**config, "files": receipts})
    table(OUT / "validation.csv", measures)
    table(OUT / "terms.csv", windows)
    (OUT / "result.md").write_text("\n".join(report) + "\n")
    dump(
        OUT / "checked.json",
        dict(checked=now(), validation=sha(OUT / "validation.csv"), terms=sha(OUT / "terms.csv")),
    )
    (V / "out/status41.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    analyze(parser.parse_args().check_only)
