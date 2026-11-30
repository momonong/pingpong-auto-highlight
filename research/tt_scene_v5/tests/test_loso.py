import pytest

from research.tt_scene_v5.corpus import folds


def test_exactly_one_capture_day_and_all_its_cameras_are_held_out():
    sessions = {f"session{i}": [f"cam{i}a", f"cam{i}b"] for i in range(5)}
    rows = [{"video_id": v, "session_id": k} for k, items in sessions.items() for v in items]
    seen = set()
    for session, train, holdout in folds(rows, {"sessions": sessions}):
        assert len(holdout) == 2 and len(train) == 8
        assert {rows[i]["session_id"] for i in holdout} == {session}
        assert session not in {rows[j]["session_id"] for j in train}
        seen.update(holdout)
    assert seen == set(range(10))
    rows[0]["session_id"] = "session4"
    with pytest.raises(ValueError, match="incompatible"):
        list(folds(rows, {"sessions": sessions}))
