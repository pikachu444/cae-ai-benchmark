from objective32 import gates


def test_exploratory_arm_stays_separate():
    result = gates(dict(history_l2_pct=61), dict(state="complete", last_valid_ms=60.05))
    assert result["reached_end"] and not result["eligible"]
    assert not gates(dict(history_l2_pct=61), dict(state="failed"))["reached_end"]
