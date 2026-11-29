"""Offline V3 population analysis, human spot checks, and original-speed reels."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from urllib.parse import quote

from research.tt_cluster_distill.reporting import (
    ASTRA,
    HIGHLIGHT_THRESHOLD,
    RENDER_FORMAT,
    SOL,
    _digest,
    _exec,
    _highlight,
    _load_rows,
    _number,
    _rate,
    _render_clip,
    _save,
    _source_info,
    _valid_times,
    _verify_video,
    _write,
)

REPORT = "full_corpus_cluster_report.md"
METRICS = "full_corpus_cluster_metrics.json"
SPOT = "spot_check_v3.md"
REVIEW_CSV = "spot_check_v3_samples.csv"
MANIFEST = "highlights_reel_v3_manifest.json"
VIDEO = "highlights_reel_v3.mp4"
PREVIEWS = "v3_previews"
LEGACY_REEL = Path(__file__).resolve().parents[2] / "data/experiments/tt-highlights-v2"
TOP_LIMIT = 15
CONTEXT_SEC = 0.85
SPOT_MINIMUM = 8
SPOT_TARGETS = {"high": 10, "middle": 10, "surprise": 10}
SPOT_NAMES = {
    "high": "高分片段（≥8）",
    "middle": "中間分數/爭議（5.5-7.9）",
    "surprise": "低本地分高評、分數翻轉與盲抽漏點",
}
SURPRISE_REASONS = {
    "blind_miss": "候選外盲抽的中央時點有回合影格證據",
    "local_to_high": "本地分落在同片下四分位，Sol 或最終裁決至少 7 分",
    "review_flip": "Sol 低於 7 分，Astra 提升至少 1 分且達 7 分",
}


def _origin(row: dict) -> str:
    return row.get("origin", "historical")


def _duration(source: dict) -> float:
    return float(source.get("duration") or source["metadata"]["duration"])


def _window(item: dict) -> tuple[float, float]:
    times = item["timestamps"]
    return times["start"], times["end"]


def _weighted_rate(observations: list, denominator: float | None = None) -> dict:
    observed_weight = sum(weight for _, weight in observations)
    successes = sum(value for value, _ in observations)
    total = sum(weight for value, weight in observations if value)
    rate = total / (denominator or observed_weight) if observed_weight else None
    return {
        "numerator": successes,
        "denominator": len(observations),
        "proportion": min(1.0, rate) if rate is not None else None,
        "observed_weight": observed_weight,
    }


def _bounded_interval(result: dict, squared_weights: float) -> list | None:
    """Hoeffding interval with fixed design weights and binary outcomes."""
    if result["proportion"] is None:
        return None
    rate = result["proportion"]
    radius = math.sqrt(squared_weights * math.log(40) / 2)
    return [max(0.0, rate - radius), min(1.0, rate + radius)]


def _candidate_estimate(group: list, labels: dict) -> dict:
    drawn = [item for item in group if item.get("designed_v3_sample")]
    strata = {}
    for item in group:
        if item.get("sample_stratum") is not None:
            stratum = str(item["sample_stratum"])
            population = item.get("sample_stratum_population")
            if stratum in strata and strata[stratum] != population:
                raise ValueError(f"Inconsistent population size for {stratum}")
            strata[stratum] = population
    sampled = {str(item["sample_stratum"]) for item in drawn}
    missing_strata = sum(name not in sampled for name in strata)
    reviewed = []
    for item in drawn:
        probability = item["inclusion_probability"]
        if not _number(probability) or not 0 < probability <= 1:
            raise ValueError(f"Drawn item has invalid inclusion probability: {item['chunk_id']}")
        if row := labels.get(item["chunk_id"], {}).get(SOL):
            reviewed.append((row, 1 / probability))
    known_population = sum(n for n in strata.values() if n is not None)
    planned_weight = sum(1 / item["inclusion_probability"] for item in drawn)
    complete = (
        bool(drawn)
        and missing_strata == 0
        and len(reviewed) == len(drawn)
        and math.isclose(planned_weight, known_population)
    )
    denominator = known_population if complete else None
    output = {
        "population": len(group),
        "design_population": known_population,
        "drawn": len(drawn),
        "reviewed": len(reviewed),
        "review_origin": dict(Counter(_origin(row) for row, _ in reviewed)),
        "unsampled_strata": missing_strata,
        "complete": complete,
    }
    for key, predicate in (("rally", lambda row: row["is_rally"]), ("highlight", _highlight)):
        rate = _weighted_rate([(predicate(row), weight) for row, weight in reviewed], denominator)
        if complete:
            squared_weights = sum(
                (weight / known_population) ** 2 for _, weight in reviewed if weight > 1
            )
            rate["conservative_95"] = _bounded_interval(rate, squared_weights)
        output[key] = rate
    return output


def _point_active(row: dict) -> bool | None:
    target = row.get("target_is_rally")
    if target is False:
        return False
    if target is True and (row.get("point_evidence") or row.get("blind_point_hit") is True):
        return True
    return None


def _point_stats(points: list, *, full_timeline: bool = False) -> dict:
    covered = [(active, weight) for _, active, weight, _ in points if active is not None]
    # An inside point contributes exactly zero to the source-time miss outcome,
    # even if nobody has classified its central rally activity.
    known_miss = [
        (not inside and active is True, weight)
        for inside, active, weight, _ in points
        if inside or active is not None
    ]
    planned_weight = sum(weight for _, _, weight, _ in points)
    reviewed = sum(review for _, _, _, review in points)
    active_rate = _weighted_rate(covered)
    miss_rate = _weighted_rate(known_miss)
    if full_timeline and planned_weight and len(known_miss) == len(points):
        squared_weights = sum((weight / planned_weight) ** 2 for _, weight in known_miss)
        miss_rate["conservative_95"] = _bounded_interval(miss_rate, squared_weights)
    elif known_miss:
        # Effective sample size only describes the observed class. It is an
        # approximation when source-time weights differ or a class is incomplete.
        total = sum(weight for _, weight in known_miss)
        effective_n = total**2 / sum(weight**2 for _, weight in known_miss)
        miss_rate["wilson_95_approx"] = _rate(
            miss_rate["proportion"] * effective_n, effective_n, interval=True
        )["wilson_95"]
    return {
        "planned": len(points),
        "planned_weight_seconds": planned_weight,
        "reviewed": reviewed,
        "unreviewed": len(points) - reviewed,
        "center_classified": len(covered),
        "center_unknown": len(points) - len(covered),
        "reviewed_but_uncertain": reviewed - len(covered),
        "active": active_rate,
        "miss": miss_rate,
    }


def _blind(controls: list, sources: dict, labels: dict, tier: str) -> dict:
    by_source: dict = defaultdict(list)
    reviewed = Counter()
    for item in controls:
        if type(item.get("in_candidate")) is not bool:
            continue
        video_id = item["video_id"]
        row = labels.get(item["chunk_id"], {}).get(tier, {})
        if row:
            reviewed[video_id] += 1
        weight = item.get("sample_stratum_weight_seconds")
        if not (_number(weight) and weight > 0):
            raise ValueError(f"Invalid blind time-stratum weight: {item['chunk_id']}")
        by_source[video_id].append((item["in_candidate"], _point_active(row), weight, bool(row)))

    def groups(points: list, n_reviewed: int) -> dict:
        return {
            "reviewed": n_reviewed,
            "overall": _point_stats(points, full_timeline=tier == SOL),
            "inside": _point_stats([point for point in points if point[0]]),
            "outside": _point_stats([point for point in points if not point[0]]),
        }

    return {
        **groups(
            [point for group in by_source.values() for point in group], sum(reviewed.values())
        ),
        "by_source": {key: groups(by_source[key], reviewed[key]) for key in sources},
    }


def _final(tiers: dict) -> dict:
    return tiers.get(ASTRA) or tiers[SOL]


def _observed(rows: list) -> dict:
    return {
        "reviewed": len(rows),
        "rally": _rate(sum(row["is_rally"] for row in rows), len(rows)),
        "highlight": _rate(sum(map(_highlight, rows)), len(rows)),
        "by_model_origin": dict(Counter(f"{row['model_tier']} / {_origin(row)}" for row in rows)),
    }


def _costs(rows: list) -> dict:
    totals = defaultdict(
        lambda: {"new_calls": 0, "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0}
    )
    for row in rows:
        if _origin(row) != "new":
            continue
        total = totals[row["model_tier"]]
        total["new_calls"] += 1
        total["cost_usd"] += row.get("cost_usd") or 0
        usage = row.get("usage") or {}
        total["input_tokens"] += usage.get("input_tokens", 0)
        total["output_tokens"] += usage.get("output_tokens", 0)
    return {
        tier: {**values, "cost_usd": round(values["cost_usd"], 8)}
        for tier, values in totals.items()
    }


def _material(tiers: dict) -> bool:
    if SOL not in tiers or ASTRA not in tiers:
        return False
    sol, astra = tiers[SOL], tiers[ASTRA]
    return (
        sol["is_rally"] != astra["is_rally"]
        or _highlight(sol) != _highlight(astra)
        or abs(sol["highlight_score"] - astra["highlight_score"]) >= 1
    )


def _candidate_metrics(plan: dict, candidates: list, labels: dict) -> list:
    groups = defaultdict(list)
    for item in candidates:
        groups[item["cluster_id"]].append(item)
    names = {
        cluster["cluster_id"]: cluster.get("name") or cluster["cluster_id"]
        for cluster in plan["clusters"]
    }
    result = []
    for group_id, group in [(None, candidates), *sorted(groups.items())]:
        pairs = [labels[item["chunk_id"]] for item in group if item["chunk_id"] in labels]
        costs = _costs([row for pair in pairs for row in pair.values()])
        spent = sum(model["cost_usd"] for model in costs.values())
        coverage = [item for item in group if item.get("historical_sample")]
        historical_only = [item for item in coverage if not item.get("designed_v3_sample")]
        unplanned = [
            item
            for item in group
            if not item.get("historical_sample") and not item.get("designed_v3_sample")
        ]
        result.append(
            {
                "group_id": group_id,
                "name": "所有候選" if group_id is None else names.get(group_id, group_id),
                "estimate": _candidate_estimate(group, labels),
                "historical_only": _observed(
                    [
                        labels[item["chunk_id"]][SOL]
                        for item in historical_only
                        if SOL in labels.get(item["chunk_id"], {})
                    ]
                ),
                "other_observed": _observed(
                    [
                        labels[item["chunk_id"]][SOL]
                        for item in unplanned
                        if SOL in labels.get(item["chunk_id"], {})
                    ]
                ),
                "final": _observed([_final(pair) for pair in pairs]),
                "pairs": sum(SOL in pair and ASTRA in pair for pair in pairs),
                "material_disagreements": sum(map(_material, pairs)),
                "current_costs": costs,
                "avg_cost_per_reviewed_clip_usd": spent / len(pairs) if pairs else None,
                "source_populations": dict(Counter(item["video_id"] for item in group)),
            }
        )
    return result


def _clock(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    millis = round(seconds * 1000)
    minutes, rem = divmod(millis, 60_000)
    secs, fraction = divmod(rem, 1000)
    hours, minutes = divmod(minutes, 60)
    lead = f"{hours}:" if hours else ""
    return f"{lead}{minutes:02d}:{secs:02d}.{fraction:03d}"


def _cell(value) -> str:
    text = " ".join(str(value if value is not None else "—").split())
    for char in ("\\", "|", "[", "]", "`", "<", ">"):
        text = text.replace(char, "\\" + char)
    return text


def _sentence(value) -> str:
    text = _cell(value)
    endings = ("。", "！", "？", ".", "!", "?")  # noqa: RUF001
    return text if text.endswith(endings) else text + "。"


def _relative(path: Path, directory: Path) -> str:
    return quote(os.path.relpath(path.resolve(), directory.resolve()), safe="/")


def _reason(row: dict) -> str:
    return " ".join((row.get("brief_reason") or row.get("evidence_summary") or "").split())


def _overlap(first: tuple, second: tuple) -> float:
    return max(0.0, min(first[1], second[1]) - max(first[0], second[0]))


def _local_quartiles(candidates: list) -> dict:
    by_source = defaultdict(list)
    for item in candidates:
        value = (item.get("features_vector") or {}).get("local_score")
        if _number(value):
            by_source[item["video_id"]].append(value)
    return {
        source: sorted(values)[math.floor(0.25 * (len(values) - 1))]
        for source, values in by_source.items()
    }


def _cut(item: dict, tiers: dict, source: dict, low_q: float | None) -> dict | None:
    row = _final(tiers)
    start, end = _window(item)
    # The source container can include an audio tail beyond the final video frame.
    end = min(end, source["_video_duration"])
    if not _valid_times(start, end):
        return None
    candidate = item["kind"] == "candidate"
    active = _point_active(row) if not candidate else None
    point_labels = (
        {tier: _point_active(label) for tier, label in tiers.items()} if not candidate else {}
    )
    with_miss = (
        next((tiers[tier] for tier in (SOL, ASTRA) if point_labels.get(tier) is True), {})
        if item.get("in_candidate") is False
        else {}
    )
    precise_start, precise_end = row.get("precise_start_sec"), row.get("precise_end_sec")
    rally = row["is_rally"] and (candidate or active is True)
    edge_start = precise_start if _number(precise_start) and start <= precise_start < end else None
    edge_end = precise_end if _number(precise_end) and start < precise_end <= end else None
    if edge_start is not None and edge_end is not None and not _valid_times(edge_start, edge_end):
        edge_start, edge_end = None, None
    action_start = edge_start if rally and edge_start is not None else start
    action_end = edge_end if rally and edge_end is not None else end
    if rally and edge_start is not None and edge_end is not None:
        basis = "評審起訖加原片緩衝"
        for tier, other in tiers.items():
            other_start, other_end = other.get("precise_start_sec"), other.get("precise_end_sec")
            if tier == row["model_tier"] or not other["is_rally"]:
                continue
            if (
                not _valid_times(other_start, other_end)
                or not start <= other_start < other_end <= end
            ):
                continue
            range_overlap = _overlap((action_start, action_end), (other_start, other_end))
            if (
                range_overlap >= 0.65 * max(action_end - action_start, other_end - other_start)
                and abs(action_start - other_start) <= 2
                and abs(action_end - other_end) <= 2
            ):
                action_start = min(action_start, other_start)
                action_end = max(action_end, other_end)
                basis = "兩級評審指向同一段動作，保留較完整起訖"
    elif rally and (edge_start is not None or edge_end is not None):
        basis = "部分起訖可見，未確認的一側保留審查窗"
    else:
        basis = "保留原審查窗，供人工確認該段動作"
    features = item.get("features_vector") or {}
    local = features.get("local_score")
    cutoff = item.get("local_score_q25", low_q)
    return {
        "chunk_id": item["chunk_id"],
        "kind": item["kind"],
        "cluster_id": item.get("cluster_id"),
        "video_id": item["video_id"],
        "video_name": Path(source["video_path"]).name,
        "video_path": source["video_path"],
        "point_sec": item.get("point_sec"),
        "in_candidate": item.get("in_candidate"),
        "target_is_rally": active,
        "point_labels": point_labels,
        "point_missed_by": with_miss.get("model_tier"),
        "point_miss_observation": with_miss.get("point_evidence"),
        "is_rally": row["is_rally"],
        "eligible_for_reel": rally,
        "model_tier": row["model_tier"],
        "origin": _origin(row),
        "highlight_score": row["highlight_score"],
        "confidence": row["confidence"],
        "rally_type": row.get("rally_type"),
        "tags": row.get("tags", []),
        "local_score": local,
        "local_score_q25": cutoff,
        "low_local": _number(local) and _number(cutoff) and local <= cutoff,
        "sol_score": tiers.get(SOL, {}).get("highlight_score"),
        "astra_score": tiers.get(ASTRA, {}).get("highlight_score"),
        "material_disagreement": _material(tiers),
        "window_start_sec": start,
        "window_end_sec": end,
        "action_start_sec": action_start,
        "action_end_sec": action_end,
        "render_start_sec": max(0, action_start - CONTEXT_SEC) if rally else start,
        "render_end_sec": min(source["_video_duration"], action_end + CONTEXT_SEC)
        if rally
        else end,
        "cut_basis": basis,
        "boundary_note": row.get("boundary_note"),
        "reason": _reason(row),
        "evidence_events": row.get("evidence_events", []),
        "point_evidence": row.get("point_evidence"),
        "frame_manifest": row.get("frame_manifest"),
        "frame_sha256": row.get("frame_sha256", []),
        "scoring_key": row.get("scoring_key"),
        "response_id": row.get("response_id"),
        "provenance": row.get("provenance"),
    }


def _rank(cut: dict) -> tuple:
    return (
        -cut["highlight_score"],
        cut["model_tier"] != ASTRA,
        -cut["confidence"],
        cut["video_id"],
        cut["chunk_id"],
    )


def _interval(cut: dict, name: str) -> tuple:
    return cut[f"{name}_start_sec"], cut[f"{name}_end_sec"]


def _restore_verified_edges(cuts: list, sources: dict) -> None:
    """Extend a partially observed rally using matching original transition receipts."""
    edit_path = LEGACY_REEL / "reel_edits.json"
    identity_path = LEGACY_REEL / "source_verification.json"
    if not edit_path.is_file() or not identity_path.is_file():
        return
    earlier = json.loads(edit_path.read_text(encoding="utf-8"))["top15"]
    identity = json.loads(identity_path.read_text(encoding="utf-8"))["inputs"]
    digest = _digest(edit_path)
    for cut in cuts:
        if not cut["eligible_for_reel"]:
            continue
        source = sources[cut["video_id"]]
        legacy_id = Path(cut["video_name"]).stem
        verified = identity.get(legacy_id, {})
        if not source.get("md5") or source["md5"] != verified.get("original_md5"):
            continue
        if source.get("size") != verified.get("source_bytes"):
            continue
        action = _interval(cut, "action")
        matches = []
        for edit in earlier:
            if edit["video_id"] != legacy_id:
                continue
            start, end = edit["start"], edit["end"]
            if not all(
                bound.get("source") == "observed_transition" and bound.get("request_ids")
                for bound in (start, end)
            ):
                continue
            legacy = start["edit_edge_sec"], end["edit_edge_sec"]
            if not _valid_times(*legacy) or legacy[1] > source["_video_duration"]:
                continue
            if _overlap(action, legacy) < 0.7 * max(action[1] - action[0], legacy[1] - legacy[0]):
                continue
            if any(abs(now - old) > 2.5 for now, old in zip(action, legacy, strict=True)):
                continue
            matches.append((edit, legacy))
        if len(matches) != 1:
            continue
        edit, legacy = matches[0]
        first, last = min(action[0], legacy[0]), max(action[1], legacy[1])
        if (first, last) == action:
            continue
        cut.update(
            action_start_sec=first,
            action_end_sec=last,
            render_start_sec=max(0, first - CONTEXT_SEC),
            render_end_sec=min(source["_video_duration"], last + CONTEXT_SEC),
            cut_basis="同一原片皆指向同一段動作，使用既有發球和死球回查補齊起訖",
            matched_boundary_receipt={
                "id": edit["chunk_id"],
                "original_md5": source["md5"],
                "manifest_sha256": digest,
                "start": edit["start"],
                "end": edit["end"],
            },
        )


def _reel(cuts: list) -> tuple[list, list]:
    chosen = []
    excluded = []
    for cut in sorted(cuts, key=_rank):
        if not cut["eligible_for_reel"]:
            continue
        duplicate = next(
            (
                old
                for old in chosen
                if old["video_id"] == cut["video_id"]
                and _overlap(_interval(old, "action"), _interval(cut, "action")) > 0
            ),
            None,
        )
        if duplicate or len(chosen) == TOP_LIMIT:
            excluded.append(
                {
                    "chunk_id": cut["chunk_id"],
                    "reason": "overlapping_action" if duplicate else "rank_limit",
                    "kept_chunk_id": duplicate["chunk_id"] if duplicate else None,
                }
            )
            continue
        chosen.append({**cut, "rank": len(chosen) + 1, "context_trimmed": False})
    by_source = defaultdict(list)
    for cut in chosen:
        by_source[cut["video_id"]].append(cut)
    for group in by_source.values():
        group.sort(key=lambda cut: cut["action_start_sec"])
        for left, right in pairwise(group):
            if left["render_end_sec"] > right["render_start_sec"]:
                midpoint = (left["action_end_sec"] + right["action_start_sec"]) / 2
                left["render_end_sec"] = min(left["render_end_sec"], midpoint)
                right["render_start_sec"] = max(right["render_start_sec"], midpoint)
                left["context_trimmed"] = right["context_trimmed"] = True
    return chosen, excluded


def _surprise(cut: dict) -> str | None:
    if cut["point_missed_by"]:
        return "blind_miss"
    sol, astra = cut["sol_score"], cut["astra_score"]
    if _number(sol) and _number(astra) and sol < 7 <= astra and astra >= sol + 1:
        return "review_flip"
    if (
        cut["kind"] == "candidate"
        and cut["low_local"]
        and (cut["highlight_score"] >= 7 or (_number(sol) and sol >= 7))
    ):
        return "local_to_high"
    return None


def _overlaps_spot(cut: dict, selected: list) -> bool:
    return any(
        old["video_id"] == cut["video_id"]
        and _overlap(_interval(old, "render"), _interval(cut, "render")) > 0
        for old in selected
    )


def _spot_reason(cut: dict, group: str) -> str:
    if group == "surprise":
        return SURPRISE_REASONS[_surprise(cut)]
    if group == "high":
        return "達 8 分但最終判非回合" if not cut["is_rally"] else "達 8 分且判定為回合"
    if cut["material_disagreement"]:
        return "同一視窗兩級評審重大分歧"
    return "具代表性的中間分數"


def _curate(cuts: list) -> dict:
    pools = {
        "high": [cut for cut in cuts if cut["highlight_score"] >= 8],
        "middle": [cut for cut in cuts if 5.5 <= cut["highlight_score"] <= 7.9],
        "surprise": [cut for cut in cuts if _surprise(cut)],
    }
    # Protect scarce high scores and confirmed missed points before filling
    # the middle band with candidates that may overlap the blind previews.
    missed_points = [cut for cut in pools["surprise"] if cut["point_missed_by"]]
    stages = [
        ("high", SPOT_MINIMUM, [cut for cut in pools["high"] if not _surprise(cut)]),
        ("surprise", SPOT_TARGETS["surprise"] // 2, missed_points),
        ("middle", SPOT_MINIMUM, [cut for cut in pools["middle"] if not _surprise(cut)]),
        ("surprise", SPOT_MINIMUM, pools["surprise"]),
        *((group, target, pools[group]) for group, target in SPOT_TARGETS.items()),
    ]
    result = {name: [] for name in SPOT_TARGETS}
    used = []
    for group, target, pool in stages:
        chosen = result[group]
        source_count = Counter(cut["video_id"] for cut in chosen)
        cluster_count = Counter(cut["cluster_id"] for cut in chosen)
        subtype_count = Counter(map(_surprise, chosen))
        options = list(pool)
        while options and len(chosen) < target:

            def key(
                cut,
                group=group,
                source_count=source_count,
                cluster_count=cluster_count,
                subtype_count=subtype_count,
            ):
                if group == "surprise":
                    return (
                        subtype_count[_surprise(cut)],
                        source_count[cut["video_id"]],
                        *_rank(cut),
                    )
                return (
                    cut["is_rally"] if group == "high" else not cut["material_disagreement"],
                    _surprise(cut) is not None,
                    source_count[cut["video_id"]],
                    cluster_count[cut["cluster_id"]],
                    *_rank(cut),
                )

            best = min(options, key=key)
            options.remove(best)
            if _overlaps_spot(best, used):
                continue
            cut = {
                **best,
                "group": group,
                "selection_reason": _spot_reason(best, group),
            }
            if group == "surprise":
                cut["surprise_basis"] = _surprise(best)
            chosen.append(cut)
            used.append(cut)
            source_count[cut["video_id"]] += 1
            cluster_count[cut["cluster_id"]] += 1
            subtype_count[_surprise(cut)] += 1
    return result


def _filter_cases(cuts: list, previews: dict) -> list:
    used = [cut for group in previews.values() for cut in group]
    options = [
        cut
        for cut in cuts
        if cut["kind"] == "candidate" and not cut["is_rally"] and _number(cut["local_score"])
    ]
    result = []
    for cut in sorted(options, key=lambda item: (-item["local_score"], *_rank(item))):
        if not _overlaps_spot(cut, used):
            selected = {
                **cut,
                "group": "filtered",
                "selection_reason": "本地規則收為候選，已評為非回合",
            }
            result.append(selected)
            used.append(selected)
        if len(result) == 2:
            break
    return result


def _validated_sources(sources: dict, items: dict, labels: dict) -> dict:
    needs_video = {items[key]["video_id"] for key in labels}
    result = {}
    for video_id, source in sources.items():
        info = dict(source)
        info["_video_duration"] = _duration(source)
        if video_id in needs_video:
            original = _source_info(
                source, {"video_path": source["video_path"], "chunk_id": video_id}
            )
            if original["audio_mode"] != "source_audio":
                raise ValueError(f"Original recording has no audio stream: {video_id}")
            info["_video_duration"] = min(info["_video_duration"], original["duration"])
        result[video_id] = info
    return result


def _video_part(cut: dict, sources: dict, originals: dict, cache: Path) -> tuple[Path, dict]:
    video_id = cut["video_id"]
    if video_id not in originals:
        originals[video_id] = _source_info(sources[video_id], cut)
    source = originals[video_id]
    if source["audio_mode"] != "source_audio":
        raise ValueError(f"Missing original audio for {cut['chunk_id']}")
    if Path(cut["video_path"]).resolve(strict=True) != Path(source["path"]):
        raise ValueError(f"Inconsistent source path for {cut['chunk_id']}")
    return _render_clip(dict(cut), source, cache)


def _render_reel(manifest: dict, target: Path, cache: Path, originals: dict | None = None) -> dict:
    cuts = manifest["cuts"]
    if not cuts:
        return {"status": "no_eligible_rallies", "clip_count": 0, "file": None}
    if manifest["render_format"] != RENDER_FORMAT or len(cuts) > TOP_LIMIT:
        raise ValueError("Incompatible V3 reel render manifest")
    originals = originals if originals is not None else {}
    parts = []
    times = []
    elapsed = 0.0
    seen = set()
    ranges = defaultdict(list)
    for index, cut in enumerate(cuts, 1):
        start, end = _interval(cut, "render")
        video_id = cut["video_id"]
        if (
            cut["rank"] != index
            or cut["chunk_id"] in seen
            or not cut["eligible_for_reel"]
            or not _valid_times(start, end)
            or any(_overlap((start, end), earlier) > 0 for earlier in ranges[video_id])
        ):
            raise ValueError(f"Invalid frozen ranked cut: {cut['chunk_id']}")
        seen.add(cut["chunk_id"])
        ranges[video_id].append((start, end))
        part, receipt = _video_part(cut, manifest["sources"], originals, cache)
        parts.append(part)
        duration = receipt["duration_sec"]
        times.append(
            {
                "chunk_id": cut["chunk_id"],
                "rank": index,
                "clip_sha256": receipt["sha256"],
                "reel_start_sec": round(elapsed, 6),
                "actual_duration_sec": duration,
            }
        )
        elapsed += duration
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache) as concat:
        concat.write("ffconcat version 1.0\n")
        for part in parts:
            concat.write(f"file {part.name}\n")
        concat.flush()
        with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
            media = Path(temporary) / VIDEO
            _exec(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-xerror",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "1",
                    "-i",
                    concat.name,
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0",
                    "-c:v",
                    "copy",
                    "-af",
                    "aresample=48000:async=1:min_hard_comp=0.015:first_pts=0",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-movflags",
                    "+faststart",
                    str(media),
                ]
            )
            expected = sum(cut["render_end_sec"] - cut["render_start_sec"] for cut in cuts)
            receipt = _verify_video(media, expected, 0.45)
            media.chmod(0o600)
            media.replace(target)
    return {
        "status": "ready",
        "clip_count": len(cuts),
        "file": target.name,
        "playback_speed": 1,
        "source_clock_expected_sec": expected,
        "timeline": times,
        **receipt,
    }


def _previews(groups: dict, reports: Path, sources: dict, originals: dict, cache: Path) -> None:
    directory = reports / PREVIEWS
    directory.mkdir(mode=0o700, exist_ok=True)
    for group, cuts in groups.items():
        for index, cut in enumerate(cuts, 1):
            part, receipt = _video_part(cut, sources, originals, cache)
            filename = f"{group}_{index:02d}_{part.stem[:12]}.mp4"
            target = directory / filename
            if not target.exists() or _digest(target) != receipt["sha256"]:
                with tempfile.TemporaryDirectory(dir=directory) as temp:
                    media = Path(temp) / filename
                    shutil.copyfile(part, media)
                    media.chmod(0o600)
                    media.replace(target)
            cut.update(preview=f"{PREVIEWS}/{filename}", media=receipt)


def _rate_text(rate: dict) -> str:
    numerator, denominator = rate["numerator"], rate["denominator"]
    if rate["proportion"] is None:
        return f"{numerator}/{denominator}（無法估計）"
    interval = rate.get("conservative_95") or rate.get("wilson_95_approx")
    limits = f"，95% {interval[0]:.1%}-{interval[1]:.1%}" if interval else ""
    return f"{numerator}/{denominator}（{rate['proportion']:.1%}{limits}）"


def _labels_text(counts: dict) -> str:
    if not counts:
        return "—"
    names = {
        SOL: "Sol",
        ASTRA: "Astra",
        "reused": "歷史重用",
        "new": "當批新評",
    }
    return "、".join(
        f"{' / '.join(names.get(part, part) for part in key.split(' / '))} {count}"
        for key, count in sorted(counts.items())
    )


def _money(value) -> str:
    return "—" if value is None else f"US${float(value):.4f}"


def _cost_text(models: dict) -> str:
    return (
        "、".join(
            f"{'Sol' if model == SOL else 'Astra' if model == ASTRA else _cell(model)} "
            f"{_money(values.get('cost_usd'))}"
            for model, values in sorted(models.items())
        )
        or "US$0"
    )


def _budget_lines(usage: dict) -> list:
    cap = usage.get("cap_usd", 70)
    spent = usage.get("spent_usd")
    held = usage.get("held_usd")
    remaining = (
        float(cap) - float(spent) - float(held) if spent is not None and held is not None else None
    )
    lines = [
        "## 費用與權杖",
        "",
        f"V3 實驗上限 {_money(cap)}，確認支出 {_money(spent)}，未結保留 {_money(held)}，"
        f"本批可用額度 {_money(remaining)}，依 V3 實驗帳本計算。",
        "",
    ]
    for key, title in (
        ("by_model", "V3 實際新計費"),
        ("historical_by_model", "重用資料的歷史成本"),
    ):
        lines.extend(
            [
                f"### {title}",
                "",
                "| 模型 | 呼叫/重用筆數 | 輸入 tokens | 輸出 tokens | USD |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        models = usage.get(key, {})
        for model, total in sorted(models.items()):
            count = total.get("calls", total.get("rows", total.get("reused_count", "—")))
            lines.append(
                f"| {_cell(model)} | {count} | {total.get('input_tokens', '—')} | "
                f"{total.get('output_tokens', '—')} | {_money(total.get('cost_usd'))} |"
            )
        if not models:
            lines.append("| — | 0 | — | — | — |")
        lines.append("")
    lines.append("群內成本依標註列歸屬。完整帳本另涵蓋可能未形成標註的收據或保留額。")
    return lines


def _blind_lines(blind: dict, sources: dict) -> list:
    lines = [
        "## 原片時間盲抽",
        "",
        "每部原片分成等長時間層，各層獨立均勻抽一點。合併影片時以時間層秒數加權。"
        "候選內外依抽樣時點與候選窗聯集判定。只有候選外的中央時點經查有正在進行的回合，"
        "才計為漏點。只在附近看見回合、定點陽性缺乏影格證據、尚未完成的樣本均另計。",
        "",
        "整片時間估計的分母涵蓋候選內點，內點即使尚未判讀也確定無漏。候選外百分比"
        "以可判定的外點為分母。若有外點缺失，整片漏點比例僅描述可判定部分。"
        "完整時間估計列出加權 Hoeffding 95% 區間。其他列採有效樣本數的近似 Wilson 區間。"
        "這些比例描述隨機時間點，無法換算整場遺漏幾個回合。",
        "",
        "| 影片 | 時點類別 | 盲抽點 | 中央判定 n | 審後仍未知 | 未審 | 正在回合 | 漏點/可判定 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    names = [("overall", "全部時間"), ("inside", "候選內"), ("outside", "候選外")]
    scope = [("全部影片", blind[SOL])]
    scope += [
        (Path(source["video_path"]).name, blind[SOL]["by_source"][key])
        for key, source in sources.items()
    ]
    for title, group in scope:
        for key, name in names:
            rate = group[key]
            active, miss = _rate_text(rate["active"]), _rate_text(rate["miss"])
            if key == "inside" and rate["planned"]:
                miss = f"0/{rate['planned']}（依定義為 0）"
            lines.append(
                f"| {_cell(title)} | {name} | {rate['planned']} | {rate['center_classified']} | "
                f"{rate['reviewed_but_uncertain']} | {rate['unreviewed']} | {active} | {miss} |"
            )
    astra = blind[ASTRA]
    outside = astra["outside"]
    lines += [
        "",
        f"Astra 條件複核 {astra['reviewed']} 點，其中候選外中央判定 "
        f"{outside['center_classified']} 點、定點漏點 {outside['miss']['numerator']} 點。"
        "各模型另列在統計 JSON。",
    ]
    return lines


def _case_lines(cut: dict, reports: Path, work: Path) -> list:
    rally = "判為回合" if cut["is_rally"] else "判為非回合"
    text = [
        "",
        f"### {_cell(cut['video_name'])} [{_clock(cut['render_start_sec'])}-"
        f"{_clock(cut['render_end_sec'])}]",
        "",
        f"{_cell(cut.get('selection_reason'))}。最終 {cut['highlight_score']:g} 分，{rally}，"
        f"{_cell(cut['model_tier'])}/{_labels_text({cut['origin']: 1}).rsplit(' ', 1)[0]}。"
        f"本地/Sol/Astra 分數 {_cell(cut['local_score'])}/{_cell(cut['sol_score'])}/"
        f"{_cell(cut['astra_score'])}。"
        + (f" 抽樣點 {_clock(cut['point_sec'])}。" if cut["point_sec"] is not None else "")
        + f" [原速片段]({cut['preview']})",
        "",
        f"判定依據 {_sentence(cut['reason'] or None)}",
    ]
    if cut.get("surprise_basis") == "local_to_high":
        text.append(f"- 同片本地分下四分位界線 {cut['local_score_q25']:.6f}。")
    if cut.get("surprise_basis") == "review_flip":
        text.append(f"- Astra 比 Sol 高 {cut['astra_score'] - cut['sol_score']:g} 分。")
    if cut["point_labels"]:
        point_labels = {True: "正在回合", False: "無回合", None: "無法確認"}
        statuses = "、".join(
            f"{tier} {point_labels[active]}" for tier, active in cut["point_labels"].items()
        )
        text.append(f"- 中央時點 {statuses}。")
    if isinstance(point := cut["point_miss_observation"], dict):
        text.append(
            f"- 定點影格 {_clock(point.get('source_sec'))} {_sentence(point.get('observation'))}"
        )
    for event in cut["evidence_events"][:3]:
        text.append(f"- {_clock(event.get('source_sec'))} {_cell(event.get('observation'))}")
    frame = cut["frame_manifest"]
    frame_link = ""
    if frame:
        evidence = Path(frame)
        if not evidence.is_absolute():
            evidence = work / evidence
        if evidence.is_file():
            frame_link = f" [影格清單]({_relative(evidence, reports)})"
    text.append(f"- 片段 ID `{cut['chunk_id']}`。{frame_link}")
    return text


def _report_text(metrics: dict, manifest: dict, reports: Path, dataset: Path) -> str:
    groups = metrics["candidate_groups"]
    all_group = groups[0]
    overall_estimate = all_group["estimate"]
    minutes = sum(map(_duration, metrics["sources"].values())) / 60
    reel = manifest["reel"]
    lines = [
        "# V3 全影片候選分群報告",
        "",
        f"凍結來源 {len(metrics['sources'])} 片，計 {minutes:.1f} 分鐘。"
        f"候選池 {overall_estimate['population']} 窗，設計樣本 {overall_estimate['drawn']} 窗，"
        f"其中已完成可比較 Sol 評分 {overall_estimate['reviewed']} 窗。"
        f"可用最終裁決共 {all_group['final']['reviewed']} 個候選。"
        + (
            f"合輯已驗證 {reel['clip_count']} 段原速音畫。 [播放合輯]({VIDEO})"
            if reel["clip_count"]
            else "目前沒有可匯出合輯的已審回合。"
        ),
        "",
        f"[人工抽查及實片]({SPOT}) · [統計 JSON]({METRICS}) · "
        f"[標註資料]({_relative(dataset, reports)}) · [凍結剪輯清單]({MANIFEST})",
        "",
        "| 原片 | 片長 | 候選數 | 候選窗聯集秒數 |",
        "|---|---:|---:|---:|",
    ]
    for video_id, source in metrics["sources"].items():
        coverage = source.get("candidate_coverage_seconds")
        lines.append(
            f"| {_cell(Path(source['video_path']).name)} | {_clock(_duration(source))} | "
            f"{all_group['source_populations'].get(video_id, 0)} | "
            f"{f'{coverage:.1f}' if coverage is not None else '—'} |"
        )
    sources = metrics["sources"].values()
    if minutes and all(s.get("excluded_seconds") is not None for s in sources):
        excluded = sum(s["excluded_seconds"] for s in sources) / 60
        lines.extend(
            [
                "",
                f"共有 {excluded:.1f} 分鐘落在候選窗以外，占原片時間 {excluded / minutes:.1%}。",
            ]
        )
    calibration = metrics["calibration"] or {}
    if metrics["cluster_version"]:
        lines.extend(
            [
                "",
                f"分群版本 `{metrics['cluster_version']}`，"
                f"基準版本 `{calibration.get('baseline_cluster_version', '—')}`，"
                f"方法為 {_cell((metrics['sampling'] or {}).get('method'))}。",
            ]
        )
    if quality := metrics["local_quality"]:
        lines.extend(
            [
                "",
                f"{_cell(quality.get('gpu'))} 以完整候選池 {quality['evaluated']} 窗核對分群，"
                f"silhouette 為 {quality['silhouette']:.4f}。"
                f"影格清單包含 {quality['n_frames']} 張抽幀。",
            ]
        )
    lines.extend(
        [
            "",
            "## 設計抽樣的 Sol 估計",
            "",
            "候選窗為抽樣單位。每窗按凍結入樣機率倒數加權，分層依影片、群組及優先級。"
            "同窗同影格、同評分標準且相容的歷史 Sol 可重用。只屬歷史或額外評讀的窗另外呈現。"
            "完成列以設計母體為分母並列保守 95% 區間。未完成列以已完成樣本權重正規化，"
            "可能受漏層或未回覆偏差影響。分數和判定來自評審模型，尚待人工覆核。",
            "",
            "| 群組 | 母體 N | 凍結抽樣 n | 已評 n/來源 | 未抽層 | 完成 | 回合 | 精華（≥7.5） |",
            "|---|---:|---:|---|---:|---|---:|---:|",
        ]
    )
    for group in groups:
        data = group["estimate"]
        status = "完整" if data["complete"] else "部分"
        rally, highlight = _rate_text(data["rally"]), _rate_text(data["highlight"])
        lines.append(
            f"| {_cell(group['name'])} | {data['population']} | {data['drawn']} | "
            f"{data['reviewed']}/{_labels_text(data['review_origin'])} | "
            f"{data['unsampled_strata']} | {status} | {rally} | {highlight} |"
        )
    if expansion := metrics.get("priority_expansion"):
        lines.extend(
            [
                "",
                "## 高價值與邊界追加標註",
                "",
                f"第一輪有 {expansion['primary_high_count']} 個最終達 8 分的抽查案例，"
                f"用量為 US${expansion['primary_spent_usd']:.2f}。"
                "第二輪在送審前一次選定第一輪尚未審查的 "
                f"{expansion['counts'].get('high_prior_yield', 0)} 個高潛力候選及 "
                f"{expansion['counts'].get('low_local_boundary', 0)} 個低本地分邊界候選。"
                "兩輪共用同一份 US$70 帳本。設計抽樣估計沿用第一輪入樣機率與樣本。"
                "第二輪結果列入下表的額外標註、最終裁決與抽查。",
            ]
        )
    lines.extend(
        [
            "",
            "## 歷史、額外標註與條件複核",
            "",
            f"每窗以已核對的 Astra 評審優先，缺 Astra 時採 Sol。Astra 依特定條件選案，"
            "含高分、低本地分、難例等。下列皆為描述性結果。重大分歧包含回合判定翻轉、"
            f"跨越 {HIGHLIGHT_THRESHOLD:g} 分門檻或分差至少 1 分。"
            "每段平均成本以本批兩級 API 費用合計除以已評的不同候選窗數，重用標註的新增費用為零。",
            "",
            "| 群組 | 僅歷史 Sol n/回合/精華 | 其餘額外 Sol n/回合/精華 | "
            "最終裁決 n/回合/精華 | 裁決來源 | 重大分歧/配對數 | V3 群內費用 | 每段平均 |",
            "|---|---|---|---|---|---:|---:|---:|",
        ]
    )
    for group in groups:
        rates = [
            " / ".join(
                [
                    str(group[key]["reviewed"]),
                    _rate_text(group[key]["rally"]),
                    _rate_text(group[key]["highlight"]),
                ]
            )
            for key in ("historical_only", "other_observed", "final")
        ]
        lines.append(
            f"| {_cell(group['name'])} | {' | '.join(rates)} | "
            f"{_labels_text(group['final']['by_model_origin'])} | "
            f"{group['material_disagreements']}/{group['pairs']} | "
            f"{_cost_text(group['current_costs'])} | "
            f"{_money(group['avg_cost_per_reviewed_clip_usd'])} |"
        )

    lines += ["", *_blind_lines(metrics["blind"], metrics["sources"])]
    lines.extend(["", "## 後續抽查依據", ""])
    for group in groups[1:]:
        high = group["final"]["highlight"]
        if high["numerator"]:
            lines.append(
                f"- 「{_cell(group['name'])}」已評 {group['final']['reviewed']} 段，"
                f"其中 {high['numerator']} 段達 {HIGHLIGHT_THRESHOLD:g} 分且判為回合，"
                "可作精彩球打分模型的正例，搭配同群普通回合訓練。"
            )
    positives = [
        group
        for group in groups[1:]
        if group["estimate"]["complete"] and group["estimate"]["highlight"]["numerator"]
    ]
    if positives:
        best = max(
            positives,
            key=lambda group: (
                group["estimate"]["highlight"]["proportion"],
                group["estimate"]["reviewed"],
            ),
        )
        lines.append(
            f"- 優先檢看片段的群組為「{_cell(best['name'])}」，設計抽樣精華結果 "
            f"{_rate_text(best['estimate']['highlight'])}。"
        )
    else:
        lines.append("- 完整設計樣本未提供 7.5 分以上回合的群組證據，應保留各群的抽查入口。")
    if groups[1:]:
        gap = max(
            groups[1:],
            key=lambda group: group["estimate"]["population"] - group["final"]["reviewed"],
        )
        missing = gap["estimate"]["population"] - gap["final"]["reviewed"]
        if missing:
            lines.append(
                f"- 最大標註缺口為「{_cell(gap['name'])}」，尚有 {missing} 個候選沒有最終裁決。"
            )
        harder = max(groups[1:], key=lambda group: group["material_disagreements"])
        if harder["material_disagreements"]:
            lines.append(
                f"- 優先核對兩級分歧的群組為「{_cell(harder['name'])}」，同窗重大分歧 "
                f"{harder['material_disagreements']}/{harder['pairs']}。"
            )
    eligible_examples = [cut for cuts in manifest["spot_checks"].values() for cut in cuts]
    favored = next((cut for cut in eligible_examples if cut["eligible_for_reel"]), None)
    rejected = next(iter(manifest["filter_cases"]), None) or next(
        (cut for cut in eligible_examples if cut["kind"] == "candidate" and not cut["is_rally"]),
        None,
    )
    missed = next((cut for cut in eligible_examples if cut["point_missed_by"]), None)
    for title, cut in (("保留回合", favored), ("過濾候選", rejected), ("盲抽漏點", missed)):
        if cut:
            point = cut["point_miss_observation"]
            reason = cut["reason"] or cut["selection_reason"]
            if title == "盲抽漏點" and isinstance(point, dict):
                reason = point.get("observation") or reason
            time_sec = cut["point_sec"] if title == "盲抽漏點" else cut["window_start_sec"]
            lines.append(
                f"- **{title}** {_clock(time_sec)}，"
                f"{_cell(cut['video_name'])}。{_sentence(reason)} [核對片段]({cut['preview']})"
            )
        elif title == "盲抽漏點":
            lines.append("- 抽查包目前沒有可播放的定點漏例。")
    lines += ["", *_budget_lines(metrics["usage"])]

    lines.extend(
        [
            "",
            "## Top 15 剪輯與原片時間",
            "",
            f"按最終分數、Astra 優先、信心及固定 ID 排序。原片同段動作排重，"
            f"動作保留原速，兩側各目標帶入 {CONTEXT_SEC:g} 秒原片緩衝。"
            "相鄰緩衝重疊時裁至動作間隔中點。未確認的邊界保留審查窗以供核對。",
            "既有發球與死球回查和本次動作可靠對應時，用原片時點補齊剪點，清單保留原始收據。",
            "",
        ]
    )
    if reel["clip_count"] < TOP_LIMIT:
        lines.append(
            f"目前入選 {reel['clip_count']} 段，較 15 段少 {TOP_LIMIT - reel['clip_count']} 段。"
        )
        lines.append("")
    if reel["clip_count"]:
        lines.extend(
            [
                f"合輯共 {_clock(reel['duration_sec'])}，已依清單核對長度及完成音畫解碼。"
                f"SHA-256 `{reel['sha256']}`。 [播放合輯]({VIDEO})",
                "",
                "| 排名 | 原片 | 原片剪點 | 合輯起點 | 評分 | 可見依據與剪點 |",
                "|---:|---|---|---|---|---|",
            ]
        )
        for cut, playback in zip(manifest["cuts"], reel["timeline"], strict=True):
            lines.append(
                f"| {cut['rank']} | {_cell(cut['video_name'])} | {_clock(cut['render_start_sec'])}-"
                f"{_clock(cut['render_end_sec'])} | {_clock(playback['reel_start_sec'])} | "
                f"{cut['highlight_score']:g}/{_cell(cut['model_tier'])} | "
                f"{_sentence(cut['reason'] or None)}{cut['cut_basis']} |"
            )
    return "\n".join(lines) + "\n"


def _review_csv(path: Path, groups: dict) -> None:
    fields = [
        "chunk_id",
        "group",
        "preview",
        "source_file",
        "source_start",
        "source_end",
        "point_sec",
        "score",
        "model",
        "decision",
        "note",
    ]
    old = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as source:
            old = {row["chunk_id"]: row for row in csv.DictReader(source)}
    contents = io.StringIO(newline="")
    output = csv.DictWriter(contents, fieldnames=fields)
    output.writeheader()
    for group, cuts in groups.items():
        for cut in cuts:
            chunk = cut["chunk_id"]
            previous = old.pop(chunk, {})
            output.writerow(
                {
                    "chunk_id": chunk,
                    "group": group,
                    "preview": cut["preview"],
                    "source_file": cut["video_name"],
                    "source_start": cut["render_start_sec"],
                    "source_end": cut["render_end_sec"],
                    "point_sec": cut["point_sec"],
                    "score": cut["highlight_score"],
                    "model": cut["model_tier"],
                    "decision": previous.get("decision", ""),
                    "note": previous.get("note", ""),
                }
            )
    output.writerows(row for row in old.values() if row.get("decision") or row.get("note"))
    _write(path, contents.getvalue())


def historical_high_references(
    reports: Path, manifest: dict, candidates: list, labels: dict
) -> list:
    """Find distinct historical positives with matching original and rendered-media receipts."""
    high = manifest["spot_checks"]["high"]
    edits_path = LEGACY_REEL / "reel_edits.json"
    source_path = LEGACY_REEL / "source_verification.json"
    dataset = reports.parent / "dataset" / "tt_highlights_v2.jsonl"
    if len(high) >= SPOT_MINIMUM or not all(
        p.is_file() for p in (edits_path, source_path, dataset)
    ):
        return []
    edits = json.loads(edits_path.read_text())
    if edits["dataset_sha256"] != _digest(dataset):
        return []
    with dataset.open(encoding="utf-8") as source:
        previous_labels = {row["chunk_id"]: row for row in map(json.loads, source)}
    older = json.loads(source_path.read_text())["inputs"]
    sources = {Path(s["video_path"]).stem: s for s in manifest["sources"].values()}
    by_source = defaultdict(list)
    for item in candidates:
        if item["kind"] == "candidate":
            by_source[item["video_id"]].append(item)
    references = []
    for edit in edits["top15"]:
        name = edit["video_id"]
        recording = sources.get(name)
        old = older.get(name, {})
        teacher = previous_labels.get(edit["chunk_id"], {})
        if not recording or edit["score"] < 8 or edit["model_tier"] != ASTRA:
            continue
        if (
            teacher.get("is_rally"),
            teacher.get("model_tier"),
            teacher.get("highlight_score"),
            teacher.get("timestamps"),
        ) != (True, ASTRA, edit["score"], edit["candidate"]):
            continue
        if not recording.get("md5") or (recording["md5"], recording["size"]) != (
            old.get("original_md5"),
            old.get("source_bytes"),
        ):
            continue
        ref = dict(
            chunk_id="v2:" + edit["chunk_id"],
            group="v2_high_reference",
            video_id=recording["video_id"],
            video_name=Path(recording["video_path"]).name,
            point_sec=None,
            render_start_sec=edit["render_start_sec"],
            render_end_sec=edit["render_end_sec"],
            model_tier=ASTRA,
            highlight_score=edit["score"],
            source_md5=recording["md5"],
            preview_sha256=edit["render_sha256"],
        )
        if _overlaps_spot(ref, high + references):
            continue
        paths = (
            p
            for folder in ("tt_samples", "recall_samples_v2")
            for p in sorted((reports / folder).glob("*_" + edit["chunk_id"] + ".mp4"))
        )
        media = next((p for p in paths if _digest(p) == ref["preview_sha256"]), None)
        if media is None:
            continue
        ref["preview"] = media.relative_to(reports).as_posix()
        old_window = (edit["candidate"]["start"], edit["candidate"]["end"])
        matches = []
        for item in by_source[recording["video_id"]]:
            window = _window(item)
            overlap = _overlap(old_window, window)
            if overlap:
                union = max(old_window[1], window[1]) - min(old_window[0], window[0])
                matches.append((overlap / union, item["chunk_id"], window))
        ref["v3_match"] = None
        if matches:
            iou, chunk, window = max(matches)
            ref["v3_match"] = dict(
                chunk_id=chunk,
                interval=window,
                iou=iou,
                scores={
                    tier: row["highlight_score"] for tier, row in labels.get(chunk, {}).items()
                },
            )
        references.append(ref)
        if len(high) + len(references) >= SPOT_TARGETS["high"]:
            break
    return references


def _spot_text(groups: dict, filtered: list, reports: Path, work: Path, references=()) -> str:
    lines = [
        "# V3 人工抽查",
        "",
        f"請在 [抽查回填表]({REVIEW_CSV}) 的 `decision` 欄填「正確」、「漏抓」或「誤判」，"
        "`note` 可寫應修正的原片時間、回合或剪點。每組從真實已評片段揀選，來源和群組盡量多樣。",
        "",
        "「漏抓」可標候選未涵蓋的回合或剪點截短。「誤判」可標非回合被判有球或把背景活動當主桌。"
        "前兩組按最終分數選樣，並保留回合判定供核對。三組各目標 8-10 段。",
        "",
    ]
    for group, cuts in groups.items():
        lines.extend([f"## {SPOT_NAMES[group]}", "", f"實際 {len(cuts)} 段。"])
        if len(cuts) < SPOT_MINIMUM:
            missing = SPOT_MINIMUM - len(cuts)
            lines.append(f"符合條件且可分開核對的樣本距最低目標仍缺 {missing} 段。")
        if group == "surprise":
            lines.extend(["", "這組符合以下至少一項條件。", ""])
            lines.extend(f"- {reason}。" for reason in SURPRISE_REASONS.values())
        lines.append("")
        for cut in cuts:
            lines.extend(_case_lines(cut, reports, work))
        lines.append("")
    if references:
        lines.extend(
            [
                "## 同原片的 V2 高分對照",
                "",
                f"本輪高分組共 {len(groups['high'])} 段。以下另列 {len(references)} 段歷史對照。"
                "這些原速實片的 V2 Astra 評分達 8 分，可在回填表標記是否認同舊評。"
                "V3 欄列出兩次候選窗交集占聯集的比例，以及該 V3 窗的評分。",
                "",
                "| 歷史實片 | 原片剪點 | V2 Astra | 最接近的 V3 候選窗 |",
                "|---|---|---:|---|",
            ]
        )
        for ref in references:
            match = ref["v3_match"]
            comparison = "兩輪候選窗沒有交集"
            if match:
                scores = "、".join(
                    f"{tier.rsplit('-', 1)[-1].title()} {score:g}"
                    for tier, score in match["scores"].items()
                )
                a, b = match["interval"]
                comparison = (
                    f"{_clock(a)} 至 {_clock(b)}，重合 {match['iou']:.0%}，{scores or '本輪未送審'}"
                )
            lines.append(
                f"| [{ref['video_name']}]({ref['preview']}) | {_clock(ref['render_start_sec'])}"
                f" 至 {_clock(ref['render_end_sec'])} | {ref['highlight_score']:g} | {comparison} |"
            )
        lines.append("")
    if filtered:
        lines.extend(["## 補充過濾案例", "", "以下供查看本地候選的誤報。", ""])
        for cut in filtered:
            lines.extend(_case_lines(cut, reports, work))
    return "\n".join(lines) + "\n"


def publish(plan: dict, dataset: Path, usage: dict, reports: Path, work: Path) -> dict:
    """Publish reports and private media for the labels durably present in dataset."""
    dataset, reports, work = map(Path, (dataset, reports, work))
    reports.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache = work / "v3-renders"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    items = {item["chunk_id"]: item for item in plan["items"]}
    sources = {source["video_id"]: source for source in plan["sources"]}
    if len(items) != len(plan["items"]) or len(sources) != len(plan["sources"]):
        raise ValueError("Duplicate plan chunk or original source ID")
    labels, dataset_hash = _load_rows(dataset, items)
    candidates = [item for item in items.values() if item["kind"] == "candidate"]
    controls = [item for item in items.values() if item["kind"] == "control"]
    sources = _validated_sources(sources, items, labels)
    metrics = {
        "schema_version": 3,
        "dataset_sha256": dataset_hash,
        "sources": sources,
        "usage": usage,
        "cluster_version": plan.get("cluster_version"),
        "calibration": plan.get("calibration"),
        "sampling": plan.get("sampling"),
        "priority_expansion": plan.get("priority_expansion"),
        "sample_seed": plan.get("seed"),
        "candidate_groups": _candidate_metrics(plan, candidates, labels),
        "blind": {tier: _blind(controls, sources, labels, tier) for tier in (SOL, ASTRA)},
        "candidate_highlight_threshold": HIGHLIGHT_THRESHOLD,
        "local_quality": plan.get("local_quality"),
    }
    thresholds = _local_quartiles(candidates)
    cuts = []
    for chunk_id, tiers in labels.items():
        item = items[chunk_id]
        video_id = item["video_id"]
        if cut := _cut(item, tiers, sources[video_id], thresholds.get(video_id)):
            cuts.append(cut)
    _restore_verified_edges(cuts, sources)
    top, excluded = _reel(cuts)
    previews = _curate(cuts)
    filtered = _filter_cases(cuts, previews)
    review_previews = {**previews, "filtered": filtered}
    originals: dict = {}
    manifest = {
        "schema_version": 3,
        "render_format": RENDER_FORMAT,
        "dataset_sha256": dataset_hash,
        "sources": sources,
        "cuts": top,
        "excluded_ranked_rows": excluded,
        "spot_checks": previews,
        "filter_cases": filtered,
    }
    manifest["reel"] = _render_reel(manifest, reports / VIDEO, cache, originals)
    _previews(review_previews, reports, sources, originals, cache)
    references = historical_high_references(reports, manifest, candidates, labels)
    manifest["historical_high_references"] = references
    _save(reports / MANIFEST, manifest)
    _save(reports / METRICS, metrics)
    _review_csv(reports / REVIEW_CSV, {**review_previews, "v2_high_reference": references})
    _write(reports / SPOT, _spot_text(previews, filtered, reports, work, references))
    _write(reports / REPORT, _report_text(metrics, manifest, reports, dataset))
    return {
        "report": str(reports / REPORT),
        "spot_check": str(reports / SPOT),
        "video": str(reports / VIDEO) if manifest["reel"]["clip_count"] else None,
        "manifest": str(reports / MANIFEST),
        "metrics": str(reports / METRICS),
        "review_csv": str(reports / REVIEW_CSV),
        "reel": manifest["reel"],
        "spot_counts": {key: len(cuts) for key, cuts in previews.items()},
    }


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        description="Re-render a V3 original-speed reel from frozen cuts"
    )
    parser.add_argument("--manifest", type=Path, default=Path("reports") / MANIFEST)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    output = args.output or args.manifest.with_name(VIDEO)
    cache = (args.work or args.manifest.parent / ".v3-render-cache") / "v3-renders"
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    result = _render_reel(manifest, output, cache)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
