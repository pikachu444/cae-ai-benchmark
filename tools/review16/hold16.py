"""Immutable original receipts, separate use restrictions. Never interrupt a current kernel."""

from context import V, rd, rows, table, dump, now, sha, commit
from roster10 import R, WAVES, slug
from main10 import ready

D = V / "out/review16"
HOLD = V / "out/status00-!00016.md"


def verify_hold():
    receipt = rd(D / "hold.json")
    assert sha(R / "roster.json") == receipt["roster"]
    for key, digest in receipt["markers"].items():
        assert sha(D / "held" / key) == digest
    for wave in list(WAVES)[4:]:
        assert not ready(wave) and not (R / slug(wave)).exists()
    assert sha(R / slug("rail") / "attempt.json") == receipt["active"]


def mark():
    verify_hold()
    data = []
    for wave in list(WAVES)[:4]:
        folder = R / slug(wave)
        if not (folder / "verified.json").exists():
            continue
        source = folder / "validation.csv"
        assert sha(source) == rd(folder / "verified.json")["sha"]
        for row in rows(source):
            is_nemo = not row["model"].startswith("lite-")
            assert (
                sha(folder / "received" / (row["id"] + ".pt"))
                == row["checkpoint_sha256"]
            )
            data.append(
                dict(
                    id=row["id"],
                    wave=wave,
                    source=sha(source),
                    checkpoint=row["checkpoint_sha256"],
                    family="PhysicsNeMo" if is_nemo else "Crashtral",
                    citation=False,
                    reason="입력 비대칭 - 비교 인용 금지"
                    if is_nemo
                    else "구버전 2개 조건 - 동일 입력 비교 제외",
                )
            )
    n = sum(r["family"] == "PhysicsNeMo" for r in data)
    table(D / "excluded.csv", data)
    dump(
        D / "exclusion.json",
        dict(
            at=now(),
            commit=commit(),
            code=sha(__file__),
            count=n,
            roster=sha(R / "roster.json"),
            excluded=sha(D / "excluded.csv"),
        ),
    )
    HOLD.write_text(f"""### 16차 동일 입력 비교 전환
- 기존 PhysicsNeMo 5종의 회수 {n}건은 **입력 비대칭 - 비교 인용 금지**. 기존 동적 Crashtral {len(data) - n}건도 2개 조건만 사용해 동일 입력 비교에서 제외합니다. 원본을 보존하고 out/review16/excluded.csv에 분리했습니다.
- 기존 혼합 대기열은 신규 제출 차단. 이미 제출한 E05·E06은 커널 안에서 분리 정지할 수 없어 일괄 회수 후 같은 제한을 적용합니다. 노트북 사용 중지. HiDeNN 작업은 유지합니다.
- 기존 15차 표는 구버전 검산 기록입니다. 신규 비교는 검증 설계 동일성, 공통 시간 격자, 초기 입력 및 세 기준선을 함께 확인합니다.
""")
    print(now(), len(data), n)


if __name__ == "__main__":
    mark()
