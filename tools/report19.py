"""Create the leader's report correction locally. Preserve every byte outside allowed fields."""

import json
from pathlib import Path
from context import V

CORRECTION = (
    "기존의 “Crashtral은 영향 없음” 판정은 틀렸다. v2 동적 Crashtral도 전역 설계 입력은 "
    "속도와 충돌체 간격 두 개뿐이었다. 요소 두께와 재료는 별도 입력이었다. "
    "입력 통일 전 동적 Crashtral 14건과 PhysicsNeMo 35건은 비교 순위에서 제외한다. "
    "800회 오차는 모델 제외에 사용하지 않는다."
)
LABEL = '<script id="report-data" type="application/json">'


def html(text):
    top, key, rem = text.rpartition(LABEL)
    data, end, tail = rem.partition("</script>")
    assert key and end
    src = json.loads(data)
    if CORRECTION in src["limits"]:
        return text
    assert data.count('"limits":[') == 1
    new = data.replace(
        '"limits":[', '"limits":[' + json.dumps(CORRECTION, ensure_ascii=False) + ","
    )
    assert json.loads(new) == dict(src, limits=[CORRECTION, *src["limits"]])
    return top + key + new + end + tail


def markdown(text):
    if CORRECTION in text:
        return text
    row = "| Crashtral E04·E08 | 학습 실패·불량 결과 포함 | {조치} | {변화} |"
    assert text.count(row) == 1
    return text.replace(
        row,
        row.replace(
            "{조치}", CORRECTION + " 전체 설계 벡터와 공통 절점 정보를 연결했다."
        ),
    )


def generate(base):
    old, new = base / "before", base / "after"
    v2 = Path("Phase01/v2")
    (new / v2).mkdir(exist_ok=True, parents=True)
    for filename, patch in (
        ("REPORT_v2_template.md", markdown),
        ("CAE_report_v2_template.html", html),
    ):
        original = (old / filename).read_bytes().decode()
        target = patch(original)
        assert patch(target) == target and CORRECTION in target
        (new / filename).write_bytes(target.encode())
    for f in ["PROTOCOL16.md", "REVIEW16.md", "FIDELITY_AUDIT.md"]:
        (new / v2 / f).write_bytes((V / "docs" / f).read_bytes())
    f = v2 / "CAE_comparison_v2.md"
    marker = "## 이전 중간 검증본"
    intro, title, history = (old / f).read_bytes().decode().partition(marker)
    assert title
    review = (new / v2 / "REVIEW16.md").read_text().split("## 첫 점검")[0]
    (new / f).write_bytes(
        (
            intro.splitlines()[0]
            + "\n\n"
            + review[review.index("## 적용 범위") :]
            + title
            + history
        ).encode()
    )


if __name__ == "__main__":
    generate(V / "out/review19")
