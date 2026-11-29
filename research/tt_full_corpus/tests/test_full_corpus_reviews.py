import base64
import json
import sqlite3

import pytest
import requests

from research.tt_cluster_distill import labeling as old
from research.tt_highlights_v1.common import ASTRA, SOL, save


def test_priority_expansion_preserves_primary_dataset_and_draw(tmp_path):
    from research.tt_full_corpus import reviews
    from research.tt_highlights_v1.common import digest, save

    def candidate(name, priority, selected):
        return dict(
            chunk_id=name,
            kind="candidate",
            video_path="recording.mp4",
            video_id="v1",
            timestamps={"start": 5, "end": 10},
            features_vector={"local_score": 1},
            selected=selected,
            designed_v3_sample=selected,
            sample_priority=priority,
            inclusion_probability=0.5,
        )

    plan = {
        "items": [
            candidate("original", "high_prior_yield", True),
            candidate("next_high", "high_prior_yield", False),
            candidate("next_boundary", "low_local_boundary", False),
            candidate("excluded", "likely_low_value", False),
        ]
    }
    path = tmp_path / "labels.jsonl"
    primary = b'{"prior":"label"}\n'
    path.write_bytes(primary)
    save(tmp_path / "plan.json", plan)
    save(tmp_path / reviews.BINDING, {"plan_sha256": reviews._sha(plan)})
    completion = dict(
        phase="finished",
        gaps=[],
        dataset_sha256=digest(path),
        plan_sha256=digest(tmp_path / "plan.json"),
        report={"spot_counts": {"high": 5}},
        usage={"budget_stop": False, "held_usd": 0, "spent_usd": 23},
    )
    save(tmp_path / "completion.json", completion)
    chunk_ids = reviews.prepare_priority_expansion(plan, tmp_path, path)["chunk_ids"]
    assert chunk_ids == ["next_boundary", "next_high"]
    items = reviews.review_items(plan, tmp_path, path)
    assert items["original"] == old._plan_items(plan)["original"]
    assert items["next_high"]["selected"] and items["next_boundary"]["selected"]
    assert not items["next_high"]["designed_v3_sample"] and not items["excluded"]["selected"]
    assert items["next_high"]["label_scope"] == "priority_expansion"
    assert not plan["items"][1]["selected"]
    path.write_bytes(primary + b'{"next":"label"}\n')
    assert reviews.prepare_priority_expansion(plan, tmp_path, path)["chunk_ids"] == chunk_ids
    path.write_bytes(b"!" + path.read_bytes()[1:])
    with pytest.raises(ValueError, match="primary dataset"):
        reviews.review_items(plan, tmp_path, path)


def test_reconciles_historical_api_receipts_without_new_billing(tmp_path, monkeypatch):
    from research.tt_full_corpus import reviews

    previous = tmp_path / "previous"
    dataset = tmp_path / reviews.LEGACY_DATASET
    save(previous / "labeling_batch.json", {"batch": old.BATCH, "dataset": str(dataset)})
    item = dict(
        chunk_id="fixture_candidate",
        source_sha256="a" * 64,
        kind="candidate",
        video_id="fixture",
        video_path="fixture.mp4",
        cluster_id="cluster",
        timestamps={"start": 0, "end": 8},
        features_vector={"local_score": 1},
        inclusion_probability=0.5,
        sample_stratum="candidate",
        selected=True,
    )
    label = dict(
        is_rally=True,
        highlight_score=7.5,
        confidence=0.9,
        rally_type=None,
        visible_strokes=3,
        precise_start_sec=1,
        precise_end_sec=7,
        evidence_summary="Synthetic rally evidence",
        uncertainties="",
        scoring_key=None,
        disputed_events=[],
        tags=[],
        evidence_events=[{"frame": 1, "observation": "Fixture event"}],
    )
    proofs, old_rows = {}, {}
    for index, model in enumerate((SOL, ASTRA), 1):
        count = reviews.FRAME_COUNTS[model]
        inputs = {"model": model}
        proof = dict(
            frame_indices=list(range(count)),
            frame_source_sec=[i / 2 for i in range(count)],
            sha256=["b" * 64] * count,
            frame_pts=list(range(count)),
            frame_time_base="1/2",
            manifest="fixture_frames.json",
        )
        proofs[model] = (inputs, proof)
        response = dict(
            id=f"fixture-response-{index}",
            status="completed",
            model=model,
            service_tier="default",
            usage={"input_tokens": 100, "output_tokens": 10},
            output=[{"type": "message", "content": [
                {"type": "output_text", "text": json.dumps(label)}
            ]}],
        )
        record = dict(
            batch=old.BATCH,
            item=item,
            model=model,
            endpoint=reviews.ENDPOINT,
            http_status=200,
            request_id=f"fixture-request-{index}",
            client_request_id=f"00000000-0000-4000-a000-{index:012d}",
            request_sha256=reviews._sha(reviews._payload(inputs, model)),
            reserved_nusd=10_000_000,
            frame_sha256=proof["sha256"],
            frame_indices=proof["frame_indices"],
            frame_source_sec=proof["frame_source_sec"],
            local_score_q25=1,
            astra_reason=None,
            response_body_b64=base64.b64encode(json.dumps(response).encode()).decode(),
        )
        record = old.Ledger._finish_ok(record, response)
        assert record["status"] == "completed"
        old_rows[model] = old._row(record)
        save(previous / old.JOURNAL / f"{record['client_request_id']}.json", record)
    dataset.write_text("".join(json.dumps(row) + "\n" for row in old_rows.values()))
    original = dataset.read_bytes()
    work, path = tmp_path / "v3", tmp_path / "new.jsonl"
    plan = {"items": [item]}
    monkeypatch.setattr(reviews, "_frame_inputs", lambda _, model, __: proofs[model])
    monkeypatch.setattr(reviews, "read_api_key", lambda: pytest.fail("unexpected dispatch"))
    result = reviews.run_reviews(plan, work, previous, path, workers=1)
    assert result["gaps"] == []
    assert result["usage"]["spent_usd"] == 0
    assert result["usage"]["reused_count"] == 2
    saved = path.read_bytes()
    rows = {r["model_tier"]: r for r in map(json.loads, saved.splitlines())}
    assert set(rows) == {SOL, ASTRA}
    for model, row in rows.items():
        assert row["origin"] == "reused"
        assert row["cost_usd"] == 0
        assert row["historical_cost_usd"] == old_rows[model]["cost_usd"]
        assert row["frame_sha256"] == old_rows[model]["frame_sha256"]
        assert row["brief_reason"] == old_rows[model]["evidence_summary"]

    assert reviews.run_reviews(plan, work, previous, path, workers=1) == result
    assert path.read_bytes() == saved
    assert dataset.read_bytes() == original
    with pytest.raises(RuntimeError, match="binding"):
        reviews.run_reviews({"items": []}, work, previous, path, workers=1)


def test_ambiguous_dispatch_keeps_the_hold_and_does_not_retry_after_restart(tmp_path, monkeypatch):
    from research.tt_full_corpus import reviews

    previous = tmp_path / "previous"
    previous.mkdir()
    plan = {
        "items": [
            {
                "chunk_id": f"c{i}",
                "kind": "candidate",
                "selected": True,
                "video_path": "fixture.mp4",
                "source_sha256": "a" * 64,
                "video_id": "fixture",
                "cluster_id": "cluster",
                "timestamps": {"start": 0, "end": 4},
                "features_vector": {"local_score": 1},
                "inclusion_probability": 0.5,
                "sample_stratum": "candidate",
            }
            for i in range(2)
        ],
    }
    inputs = {
        "instructions": "fixture",
        "input": [{"role": "user", "content": []}],
        "text": {"format": {"name": "fixture", "schema": {"properties": {}, "required": []}}},
    }
    monkeypatch.setattr(reviews, "_frame_inputs", lambda *_: (inputs, {}))
    preflights = []

    def count(*_args):
        preflights.append(True)
        return 4_000, "req_count"

    monkeypatch.setattr(reviews, "_count", count)
    monkeypatch.setattr(reviews, "read_api_key", lambda: "unit-test-key")
    monkeypatch.setattr(reviews, "CAP", 115_000_000)
    calls = []

    def transmitted(*_args, **kwargs):
        calls.append(kwargs["headers"]["X-Client-Request-Id"])
        raise requests.ReadTimeout

    monkeypatch.setattr(requests.Session, "post", transmitted)
    work, path = tmp_path / "v3", tmp_path / "new.jsonl"
    result = reviews.run_reviews(plan, work, previous, path, workers=2)
    assert len(calls) == 1
    assert result["usage"]["spent_usd"] == 0
    # 4,000 estimated inputs + 1,024 pad at 12h rate + 4,096 output at Standard rate.
    assert result["usage"]["held_usd"] == 0.06608
    assert result["usage"]["spend_upper_usd"] == 0.06608
    assert result["usage"]["budget_stop"]
    gaps = {g["status"]: g for g in result["gaps"]}
    assert gaps["unknown"]["client_request_id"] == calls[0]
    assert gaps["budget_stop"]["chunk_id"] != gaps["unknown"]["chunk_id"]

    initial_preflights = len(preflights)
    restarted = reviews.run_reviews(plan, work, previous, path, workers=2)
    assert len(calls) == 1
    assert len(preflights) == initial_preflights
    assert restarted == result
    assert path.read_bytes() == b""

    work.joinpath(reviews.JOURNAL).unlink()
    with sqlite3.connect(work / reviews.JOURNAL):
        pass
    with pytest.raises(RuntimeError, match="binding"):
        reviews.run_reviews(plan, work, previous, path, workers=2)
    assert len(calls) == 1


def test_center_activity_requires_citation_at_target_and_checks_candidate_membership():
    from research.tt_full_corpus import reviews

    item = {"kind": "control", "point_sec": 3.02, "in_candidate": False}
    frame = {"point_frame_position": 3, "point_frame_source_sec": 3.0}
    active = {"target_is_rally": True, "evidence_events": [{"frame": 3}]}

    assert reviews._blind_point(item, active, frame) == (True, "hit")
    assert reviews._blind_point(item, dict(active, evidence_events=[{"frame": 2}]), frame) == (
        None,
        "missing_point_evidence",
    )
    assert reviews._blind_point(dict(item, in_candidate=True), active, frame) == (
        False,
        "in_candidate",
    )
    inactive = dict(active, target_is_rally=False)
    assert reviews._blind_point(item, inactive, frame) == (False, "not_rally_at_point")
    assert reviews._blind_point(item, dict(inactive, evidence_events=[{"frame": 2}]), frame) == (
        None,
        "missing_point_evidence",
    )


def test_metering_accounts_for_cache_duration_and_rejects_bad_details():
    from research.tt_full_corpus import reviews

    usage = {
        "input_tokens": 1000,
        "output_tokens": 50,
        "total_tokens": 1050,
        "input_tokens_details": {
            "cached_tokens": 200,
            "cache_write_tokens": 300,
            "cache_write_tokens_details": {"ttl_12h_tokens": 100, "ttl_30m_tokens": 200},
        },
        "output_tokens_details": {"reasoning_tokens": 20},
    }
    assert reviews._meter_cost(SOL, usage) == (2_520_000, 2_520_000)
    unknown_ttl = dict(
        usage,
        input_tokens_details={"cached_tokens": 200, "cache_write_tokens": 300},
    )
    assert reviews._meter_cost(SOL, unknown_ttl) == (2_270_000, 3_020_000)
    with pytest.raises(ValueError):
        reviews._meter_cost(SOL, dict(usage, input_tokens_details={"cached_tokens": True}))
