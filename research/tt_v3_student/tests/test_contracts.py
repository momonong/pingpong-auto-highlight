"""Regression checks for the budget, held-out separation, and comparison metrics."""

import json
from contextlib import closing

import numpy as np
import pytest

from research.tt_cluster_distill.frames import _select_frames
from research.tt_full_corpus import reviews
from research.tt_v3_student.campaign import BATCH, CAP
from research.tt_v3_student.corpus import ASTRA
from research.tt_v3_student.evaluate import kendall_b, ndcg, read_human
from research.tt_v3_student.features import cadence
from research.tt_v3_student.ranking import build_pairs


def test_50_usd_ledger_blocks_requests_that_would_exceed_remaining(tmp_path):
    binding = {"batch": BATCH, "cap_nusd": CAP}
    ledger = reviews._Ledger(tmp_path, tmp_path / "labels.jsonl", {}, binding)
    with closing(ledger.connection):
        ledger.committed = CAP - 1
        with ledger.condition, pytest.raises(reviews.BudgetReached):
            ledger.check_dispatch(reviews.ASTRA)
        assert ledger.budget_stopped
        assert ledger.records == {}
    status = reviews.usage_summary(tmp_path, batch=BATCH, cap=CAP)
    assert status["cap_usd"] == 50
    assert status["budget_stop"]
    assert status["spent_usd"] == 0


def test_preference_pairs_keep_all_heldout_sources_out_of_training():
    def row(chunk, video, n, rally, score, strokes, tags):
        return {
            "chunk_id": chunk,
            "video_id": video,
            "timestamps": {"start": n, "end": n + 5},
            "split": "train" if video == "train-film" else "val",
            "is_rally": rally,
            "highlight_score": score,
            "visible_strokes": strokes,
            "tags": tags,
            "model_tier": ASTRA,
            "review_batch": BATCH,
            "augmentation_roles": [],
        }

    data = [
        row("hero", "train-film", 0, True, 8, 5, []),
        row("short", "train-film", 7, True, 6, 2, []),
        row("fault", "train-film", 14, False, 3, 1, ["net_error"]),
        row("idle", "train-film", 22, False, 1, None, ["ball_retrieval"]),
        row("held", "held-film", 7, True, 9, 7, []),
    ]
    cohort = {
        "items": {r["chunk_id"]: r for r in data},
        "membership": {"train-film": "train", "held-film": "val"},
    }
    meta = {r["chunk_id"]: {"motion_energy_p85": 0.5} for r in data}
    pairs, _ = build_pairs(cohort, data, meta)
    assert {(p["type"], p["preferred"], p["other"]) for p in pairs} == {
        ("highlight_over_short", "hero", "short"),
        ("rally_over_fault", "short", "fault"),
        ("fault_over_idle", "fault", "idle"),
    }


def test_ranking_metric_integrity_with_ties_and_reverse_order():
    grades = np.array([9.0, 7.0, 1.0])
    assert ndcg(grades, grades) == pytest.approx(1)
    assert 0 < ndcg(-grades, grades) < ndcg(grades, grades)
    assert kendall_b(-grades, grades) == pytest.approx(-1)
    ties = np.array([1.0, 1.0, 1.0])
    assert kendall_b(ties, grades) is None
    assert ndcg(ties, grades, 1) == pytest.approx(np.mean(np.exp2(grades) - 1) / 511)


def test_dense_frame_review_retains_context_and_more_actual_motion_frames():
    times = np.arange(300) / 30
    chosen, point = _select_frames(times, 12, None, None, {"start": 2.0, "end": 4.5})
    assert point is None
    assert chosen[0] == 0 and chosen[-1] == len(times) - 1
    assert len(chosen) == len(set(chosen)) == 12
    assert sum(2 <= times[i] <= 4.5 for i in chosen) == 10
    with pytest.raises(ValueError):
        _select_frames(times, 12, None, None, {"start": 2.0, "end": 50})


def test_regulated_transient_run_resets_across_pauses():
    mean, variance, streak = cadence(np.array([1.0, 1.3, 1.6, 1.9, 3.5, 3.8]))
    assert mean == pytest.approx(0.3)
    assert variance == pytest.approx(0)
    assert streak == 4


def test_trajectory_fault_requires_referenced_pts_on_both_sides():
    proof = {
        "frame_source_sec": [100.0, 101.0, 101.1, 101.2, 102.5],
        "frame_pts": [0, 100, 110, 120, 250],
    }
    label = {
        "rally_type": None,
        "tags": [],
        "evidence_events": [{"frame": 2}, {"frame": 4}],
        "fault_evidence": {
            "kind": "net_error",
            "before_frame": 2,
            "after_frame": 4,
            "observation": "The cited ball returns from the net.",
        },
    }
    reviews._trajectory_fault(label, proof)
    assert label["fault_evidence"]["source_pts"] == [100, 120]
    assert label["tags"] == ["net_error"]
    label["fault_evidence"]["after_frame"] = 3
    with pytest.raises(ValueError, match="two valid"):
        reviews._trajectory_fault(label, proof)


def test_human_review_preserves_zero_and_scored_practice(tmp_path):
    clips = [
        {"id": "A01", "chunk_id": "empty"},
        {"id": "A04", "chunk_id": "match"},
        {"id": "A08", "chunk_id": "practice_unscored"},
        {"id": "A10", "chunk_id": "practice_scored"},
    ]
    (tmp_path / "human_blind_manifest.json").write_text(
        json.dumps({"sha256": "blind-sha", "clips": clips})
    )
    feedback = tmp_path / "human_ratings.csv"
    feedback.write_text(
        "clip_id,score_0_to_10,review_group,note\n"
        "A01,0,idle,\nA04,6,match,short\nA08,,practice,\nA10,8,practice,\n"
    )
    raw, relevance, receipt = read_human(tmp_path, None)
    assert raw == {"empty": 0, "match": 6, "practice_scored": 8}
    assert relevance == {"empty": 0, "match": 6, "practice_unscored": 0, "practice_scored": 0}
    assert receipt["status"] == "received"
    assert receipt["reviewed_count"] == 4
    assert receipt["group_counts"] == {"match": 1, "practice": 2, "idle": 1}
    assert receipt["clips"][-1]["group"] == "practice"
    assert receipt["clips"][-1]["score"] == 8
