import json

import numpy as np
import pytest

from research.tt_full_corpus import reviews
from research.tt_scene_v4 import features, model, report, review, train


def test_ranker_only_receives_admitted_match_windows(monkeypatch):
    scene = np.array(
        [[0.82, 0.12, 0.06], [0.21, 0.75, 0.04], [0.27, 0.03, 0.70], [0.48, 0.30, 0.22]]
    )
    monkeypatch.setattr(model, "scene_inputs", lambda *args: scene)
    monkeypatch.setattr(model, "scene_probabilities", lambda *args: scene)
    monkeypatch.setattr(model, "quality_features", lambda rows: np.array(rows))
    calls = []

    def quality(_weights, values, prior):
        calls.append(values.tolist())
        assert prior.tolist() == [[1, 2]]
        return np.array([8.0])

    monkeypatch.setattr(model, "match_quality", quality)
    weights = {"variant": "scene_signals", "scene": {}, "threshold": 0.50, "ranker": {}}
    old = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    result = model.predict(weights, ["match", "drill", "idle", "low-confidence match"], old)
    assert result["admitted"].tolist() == [True, False, False, False]
    assert result["scores"].tolist() == [8, 0, 0, 0]
    assert calls == [["match"]]


def test_scene_evidence_can_reject_an_overconfident_match():
    def signals(density, context_density, variance, context_variance):
        return {
            "rhythm": dict(density=density, valid_intervals=9, gap_variance_sec2=variance),
            "context_rhythm": dict(
                density=context_density, valid_intervals=16, gap_variance_sec2=context_variance
            ),
        }

    guards = dict(low_density=0.95, minimum_contrast=0.03, periodic_variance=0.04)
    values = [
        signals(0.61, 0.60, 0.08, 0.06),
        signals(1.4, 1.1, 0.01, 0.02),
        signals(1.05, 0.51, 0.07, 0.06),
    ]
    probability = np.array([[0.95, 0.03, 0.02]] * 3)
    classification, admitted, guards_fired = model.gated_scenes(
        probability, 0.6, model.scene_evidence(values, guards)
    )
    assert classification.tolist() == [2, 1, 0]
    assert admitted.tolist() == [False, False, True]
    assert guards_fired.tolist() == [2, 1, 0]


def test_scene_report_needs_in_window_serve_evidence():
    label = {
        "scene_type": "match_play",
        "confidence": 0.9,
        "serve_present": True,
        "serve_frame": 1,
        "signal": "point_sequence",
        "evidence_events": [
            {"frame": 1, "observation": "serve"},
            {"frame": 2, "observation": "return"},
        ],
        "brief_reason": "Observed point sequence",
    }
    record = {"frame_proof": {"frame_source_sec": [8.0, 10.5, 11.3], "frame_pts": [80, 105, 113]}}
    source = {"timestamps": {"start": 10, "end": 12}}
    body = {
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(label)}]}
        ]
    }
    result = review.decode(record, source, body)
    assert result["serve_claimed"] is True
    assert result["serve_present"] is False
    assert result["serve_sec"] is None
    assert result["serve_unverified"] is True
    assert result["contextual_only"] is False
    assert result["evidence_events"][1]["source_pts"] == 105


def test_training_ignores_entire_held_out_source_and_uncertain_scene():
    held = {"video_id": "validation", "timestamps": {"start": 1, "end": 5}}
    usable = {"video_id": "training", "timestamps": {"start": 5, "end": 9}}
    cohort = {
        "items": {"val": dict(held, session_id="beta"), "train": dict(usable, session_id="alpha")},
        "membership": {"validation": "val", "training": "train"},
    }
    v4 = [
        dict(
            held,
            chunk_id="val",
            model_tier=review.SOL,
            scene_type="drill",
            split="val",
            signal="repeated_exchange",
            confidence=0.94,
            contextual_only=False,
        ),
        dict(
            usable,
            chunk_id="train",
            model_tier=review.SOL,
            scene_type="uncertain",
            split="train",
            signal="insufficient_evidence",
            confidence=0.62,
            contextual_only=False,
        ),
    ]
    labels = train.consensus(v4)
    assert labels.keys() == {"val"}
    assert not train.materialize(cohort, labels, old={})


def test_rhythm_requires_multiple_adjacent_intervals():
    small = features.summarize_hit_gaps(np.array([1.0, 1.7]), 8.0)
    assert small["valid_intervals"] == 1
    assert small["gap_variance_sec2"] is None
    enough = features.summarize_hit_gaps(np.array([0.1, 0.3, 0.8, 2.5]), 8.0)
    assert enough["valid_intervals"] == 2
    assert np.isclose(enough["gap_variance_sec2"], 0.0225)


def test_supplement_uses_only_the_remaining_budget():
    def receipt(cap_nusd, spend, peak):
        basis = reviews._totals([], cap=cap_nusd)
        return basis | {
            "spent_usd": spend,
            "spend_upper_usd": spend,
            "peak_reserved_usd": peak,
            "verified_frame_manifests": 1,
        }

    initial = receipt(45 * reviews.NANO, 12.5, 15.0)
    extra = receipt(int(32.5 * reviews.NANO), 1.75, 4.1)
    cumulative = report.combined_usage(initial, extra)
    assert cumulative["spent_usd"] == 14.25
    assert cumulative["remaining_usd"] == 30.75
    assert cumulative["peak_reserved_usd"] == 16.6
    with pytest.raises(ValueError, match="did not share"):
        report.combined_usage(initial, receipt(45 * reviews.NANO, 1.75, 4.1))
