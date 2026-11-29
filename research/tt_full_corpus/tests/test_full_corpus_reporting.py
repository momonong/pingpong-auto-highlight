from research.tt_full_corpus.reporting import (
    SOL,
    SPOT_TARGETS,
    _blind,
    _candidate_estimate,
    _curate,
    _point_active,
)


def test_prior_high_references_require_matching_source_and_preview(tmp_path, monkeypatch):
    import json

    from research.tt_full_corpus import reporting
    from research.tt_highlights_v1.common import digest, save

    legacy = tmp_path / "prior"
    monkeypatch.setattr(reporting, "LEGACY_REEL", legacy)
    reports = tmp_path / "reports"
    previews = reports / "tt_samples"
    previews.mkdir(parents=True)
    dataset = tmp_path / "dataset" / "tt_highlights_v2.jsonl"
    dataset.parent.mkdir()
    earlier = dict(
        chunk_id="earlier",
        is_rally=True,
        model_tier=reporting.ASTRA,
        highlight_score=8,
        timestamps={"start": 4, "end": 8},
    )
    dataset.write_text(json.dumps(earlier) + "\n")
    preview = previews / "fixture_earlier.mp4"
    preview.write_bytes(b"approved preview fixture")
    edit = dict(
        chunk_id="earlier",
        video_id="fixture",
        score=8,
        model_tier=reporting.ASTRA,
        candidate=earlier["timestamps"],
        render_start_sec=4,
        render_end_sec=8,
        render_sha256=digest(preview),
    )
    save(legacy / "source_verification.json", {"inputs": {"fixture": {
        "original_md5": "fixture-md5", "source_bytes": 10,
    }}})
    save(legacy / "reel_edits.json", {"dataset_sha256": digest(dataset), "top15": [edit]})
    high = [{"chunk_id": "v3_first", "video_id": "v3",
             "render_start_sec": 1, "render_end_sec": 3}]
    manifest = {
        "spot_checks": {"high": high},
        "sources": {"v3": {
            "video_id": "v3", "video_path": "fixture.mp4", "md5": "fixture-md5", "size": 10,
        }},
    }
    refs = reporting.historical_high_references(reports, manifest, [], {})
    assert len(refs) == 1 and refs[0]["preview_sha256"] == digest(preview)
    assert refs[0]["preview"] == "tt_samples/fixture_earlier.mp4"
    assert [row["chunk_id"] for row in high] == ["v3_first"]
    preview.write_bytes(b"mismatched preview")
    assert reporting.historical_high_references(reports, manifest, [], {}) == []


def test_estimate_uses_frozen_draw_with_compatible_reuse():
    def item(chunk, stratum, n, probability, drawn=True):
        return {
            "chunk_id": chunk,
            "designed_v3_sample": drawn,
            "sample_stratum": stratum,
            "sample_stratum_population": n,
            "inclusion_probability": probability,
        }

    items = [
        item("a", "a", 1, 1),
        item("b", "b", 9, 1 / 9),
        item("c", "b", 9, 1 / 9, False),
    ]
    labels = {
        "a": {SOL: {"is_rally": True, "highlight_score": 8, "origin": "reused"}},
        "b": {SOL: {"is_rally": False, "highlight_score": 0, "origin": "new"}},
        "c": {SOL: {"is_rally": True, "highlight_score": 9, "origin": "reused"}},
    }
    result = _candidate_estimate(items, labels)
    assert result["rally"]["proportion"] == 0.1
    assert result["review_origin"] == {"reused": 1, "new": 1}
    assert result["complete"] is True


def test_group_cost_combines_both_tiers_per_distinct_reviewed_clip():
    from research.tt_full_corpus.reporting import ASTRA, _candidate_metrics

    items = [
        {"chunk_id": cid, "video_id": "one", "cluster_id": "group", "sample_stratum": "stratum"}
        for cid in ("new", "prior", "unsent")
    ]
    labels = {}
    for chunk, tier, origin, cost in [
        ("new", SOL, "new", 0.02),
        ("new", ASTRA, "new", 0.08),
        ("prior", SOL, "reused", 0),
    ]:
        labels.setdefault(chunk, {})[tier] = dict(
            model_tier=tier, origin=origin, cost_usd=cost, is_rally=True, highlight_score=7
        )
    groups = _candidate_metrics({"clusters": [{"cluster_id": "group"}]}, items, labels)
    assert all(group["avg_cost_per_reviewed_clip_usd"] == 0.05 for group in groups)


def test_window_rally_is_insufficient_to_count_a_missed_point():
    assert _point_active({"is_rally": True, "target_is_rally": True}) is None
    assert _point_active({"is_rally": True, "target_is_rally": False}) is False
    assert _point_active({"is_rally": True, "target_is_rally": True, "point_evidence": [1]}) is True


def test_blind_source_time_uses_duration_weights_and_separate_denominators():
    points = [
        {
            "chunk_id": "outside",
            "video_id": "short",
            "in_candidate": False,
            "sample_stratum_weight_seconds": 25,
        },
        {
            "chunk_id": "inside",
            "video_id": "long",
            "in_candidate": True,
            "sample_stratum_weight_seconds": 75,
        },
    ]
    labels = {"outside": {SOL: {"target_is_rally": True, "point_evidence": [1]}}}
    result = _blind(points, {"short": {}, "long": {}}, labels, SOL)
    assert result["overall"]["miss"]["proportion"] == 0.25
    assert result["overall"]["miss"]["denominator"] == 2
    assert result["overall"]["active"]["denominator"] == 1
    assert result["outside"]["miss"]["proportion"] == 1
    assert result["by_source"]["long"]["inside"]["miss"]["numerator"] == 0


def test_three_spot_groups_preserve_thresholds_and_admit_score_label_conflicts():
    def cut(chunk, score, sec, **overrides):
        return {
            "chunk_id": chunk,
            "kind": "candidate",
            "video_id": "v",
            "cluster_id": "c",
            "model_tier": SOL,
            "confidence": 0.9,
            "is_rally": True,
            "highlight_score": score,
            "sol_score": score,
            "astra_score": None,
            "local_score": 0.7,
            "low_local": False,
            "point_missed_by": None,
            "rally_reversed": False,
            "material_disagreement": False,
            "eligible_for_reel": True,
            "render_start_sec": sec,
            "render_end_sec": sec + 1,
            **overrides,
        }

    rows = [
        cut("high_non_rally", 8, 0, is_rally=False, eligible_for_reel=False),
        cut("middle_non_rally", 5.5, 2, is_rally=False, eligible_for_reel=False),
        cut("ordinary_rejection", 1, 4, is_rally=False, eligible_for_reel=False),
        cut("blind_miss", 4, 6, point_missed_by=SOL, kind="control"),
        cut("low_local_sol7", 6, 8, low_local=True, sol_score=7, astra_score=6),
        cut("score_reversal", 7.5, 10, sol_score=6, astra_score=7.5),
        cut("minor_reversal", 7, 12, sol_score=6.7, astra_score=7),
    ]
    groups = _curate(rows)
    assert all(limit == 10 for limit in SPOT_TARGETS.values())
    assert [row["chunk_id"] for row in groups["high"]] == ["high_non_rally"]
    assert {"middle_non_rally", "minor_reversal"} <= {row["chunk_id"] for row in groups["middle"]}
    assert {row["chunk_id"] for row in groups["surprise"]} == {
        "blind_miss",
        "low_local_sol7",
        "score_reversal",
    }
    # A nearby middle-scoring candidate can overlap the blind preview but
    # does not show the classification of the actual sampled point.
    with_neighbor = _curate([*rows, cut("neighbor", 6, 6.5)])
    assert "blind_miss" in {row["chunk_id"] for row in with_neighbor["surprise"]}
