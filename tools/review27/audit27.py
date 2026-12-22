"""Rebuild the 15 training-mesh summaries without loading a single holdout design."""

from context import V, rd, sha, dump, now, commit
from csv import DictReader
from statistics import median
import math, hashlib, subprocess

D = V / "out/review27"
EX = [f"E{i:02}" for i in range(1, 11)] + ["E8", "E9", "01", "02", "09"]
WATCH = ["meshgraphnet", "meshgraphnet_ar", "figconvunet"]


def checked(ex):
    path = D / "mesh" / ex
    check = rd(path / "verified.json")
    # E07 predates the path fix used only for E03/E08/E10.
    rev = "03b5e2f" if ex == "E07" else "beb45c6"
    source = subprocess.check_output(
        ["git", "show", rev + ":tools/review27/mesh27.py"], cwd=V
    )
    assert (
        check["commit"].startswith(rev)
        and check["source"] == hashlib.sha256(source).hexdigest()
    )
    assert check["sha"] == sha(path / "geometry.csv")
    with (path / "geometry.csv").open() as stream:
        rows = list(DictReader(stream))
    assert len(rows) == len(set(r["id"] for r in rows)) == check["n_train"]
    for k, v in check["median"].items():
        vals = [float(r[k]) for r in rows]
        assert math.isclose(median(vals), v) and math.isclose(
            max(vals), check["maximum"][k]
        )
    assert check["maximum"]["isolated"] == check["maximum"]["fig_out"] == 0
    assert check["maximum"]["capacity_max"] <= 128
    return check


def render():
    data = [checked(ex) for ex in EX]
    assert len(set(s["ex"] for s in data)) == len(data) == 15
    text = (
        (V / "tools/review27/method27.md")
        .read_text()
        .replace("TRAIN_COUNT", str(sum(s["n_train"] for s in data)))
    )

    def table(head, body):
        return (
            "\n| "
            + head
            + " |\n|"
            + "---|" * (head.count("|") + 1)
            + "\n"
            + "\n".join(
                "| " + " | ".join([s["ex"], *body(s, s["median"])]) + " |" for s in data
            )
            + "\n"
        )

    text += table(
        "예제 | 설계 | 절점 | 자기만 % | 이웃 0.05 / 0.25 | 후보 반경 8 / 32 | Transolver N/128 | FIG 기존 밖 % | 점유 % | 점/점유 칸 | d16",
        lambda s, m: [
            str(s["n_train"]),
            f"{m['n']:g}",
            f"{m['geo_self']:.2f}",
            f"{m['n_small']:g} / {m['n_big']:g}",
            " / ".join(f"{x:.4f}" for x in s["radii"]),
            f"{m['slice_load']:.1f}",
            f"{m['fig_old_out']:.2f}",
            f"{m['occupied']:.2f}",
            f"{m['points_per_occupied']:.2f}",
            f"{m['d16']:.3f}",
        ],
    )
    text += "\n## 구조 간선과 접촉 간선\n\n처음·중간·끝의 실제 학습 변형장에서 2 ms 격자에 맞춘 세 시점만 본다. AR 추가 간선은 비구조 무향 수, 경계는 변형체 마스크가 다른 끝점 쌍, 참여는 간선에 닿은 절점 비율이다. 최대는 이 세 시점 중 설계별 최대다. 정적은 AR 적용 범위 밖이다.\n"
    text += table(
        "예제 | 구조 간선 | 성분 | 변 길이 mm | 15단계 전체 / 성분 % | 도달 mm | AR 반경 mm | 추가 처음 / 최대 | 경계 최대 | 참여 최대 %",
        lambda s, m: [
            f"{m['edges']:g}",
            f"{m['components']:g}",
            f"{m['edge_mm']:.2f}",
            f"{m['hop15_all']:.2f} / {m['hop15_component']:.2f}",
            f"{m['hop15_mm']:.2f}",
            *(
                [
                    f"{m['ar_mm']:.2f}",
                    f"{m['ar_extra0']:g} / {m['ar_extra_max']:g}",
                    f"{m['ar_cross']:g}",
                    f"{m['ar_participation']:.1f}",
                ]
                if "ar_mm" in m
                else ["해당 없음"] * 4
            ),
        ],
    )
    text += "\n## 두 Crashtral-lite 모델의 공통 라우팅\n\n조회는 요소에서 같은 부품의 패치로 가중치가 양수인 경로다. 연결 요소 비율은 커넥터 부재 시 생략한다.\n"
    text += table(
        "예제 | 요소 | 패치 | 요소/패치 | 패치 척도 mm | 조회 수 | 자기만 % | 커넥터 | 연결 요소 %",
        lambda s, m: [
            f"{m['elements']:g}",
            f"{m['patches']:g}",
            f"{m['patch_load']:.1f}",
            f"{m['patch_mm']:.2f}",
            f"{m['neighbor_count']:.2f}",
            f"{m['liif_self']:.2f}",
            f"{m['connectors']:g}",
            f"{m['connector_fraction']:.2f}" if m["connectors"] else "없음",
        ],
    )
    return text


if __name__ == "__main__":
    import sys

    path = V / "docs/MESH27.md"
    content = render()
    if sys.argv[1:] == ["--publish"]:
        from lane25 import locked

        assert path.read_text() == content
        with locked() as q:
            q["audit27_suspects"] = WATCH
            q["mesh27"] = dict(time=now(), code=commit(), table=sha(path))
        dump(
            D / "priorities.json",
            dict(at=now(), watch=WATCH, sha=sha(path), code=commit()),
        )
    elif sys.argv[1:] == ["--check"]:
        assert path.read_text() == content
    else:
        assert not path.exists()
        path.write_text(content)
