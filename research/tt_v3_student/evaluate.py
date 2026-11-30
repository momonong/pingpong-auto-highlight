"""Compare fixed-window ranking and rally decisions on the original holdout."""

import csv
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from research.tt_full_corpus.reviews import NANO
from research.tt_highlights_v1.common import digest, read
from research.tt_v3_student.campaign import read_ledger
from research.tt_v3_student.clips import RATING_FIELDS, choose_distinct
from research.tt_v3_student.corpus import ASTRA, SOL, V3
from research.tt_v3_student.model import confusion, measure

HEURISTIC = "local_heuristic"
STUDENT = "local_v3_student"
MODELS = (HEURISTIC, STUDENT, SOL, ASTRA)


def ordered(scores: dict, allowed: set[str] | None = None) -> list[str]:
    return sorted(
        (key for key in scores if allowed is None or key in allowed),
        key=lambda key: (-scores[key], key),
    )


def ndcg(predicted: np.ndarray, labels: np.ndarray, k: int = 10) -> float | None:
    if len(predicted) != len(labels) or not len(labels):
        raise ValueError("NDCG requires aligned, nonempty ratings")
    weights = 1 / np.log2(np.arange(2, min(k, len(labels)) + 2))
    gain = np.exp2(labels) - 1.0
    scores = -predicted
    # Average gain across exact ties in the predicted rank, including ties at k.
    permutation = np.argsort(scores, kind="stable")
    tie_neutral = gain[permutation].copy()
    new = np.flatnonzero(np.diff(scores[permutation], prepend=-np.inf))
    for a, b in zip(new, np.r_[new[1:], len(scores)], strict=True):
        tie_neutral[a:b] = tie_neutral[a:b].mean()
    ideal = float(np.dot(np.sort(gain)[::-1][:k], weights))
    return float(np.dot(tie_neutral[:k], weights) / ideal) if ideal > 0 else None


def kendall_b(predicted: np.ndarray, labels: np.ndarray) -> float | None:
    if len(predicted) != len(labels) or not len(labels):
        raise ValueError("Kendall requires aligned, nonempty ratings")
    r, s = np.triu_indices(len(labels), k=1)
    a, b = np.sign(predicted[r] - predicted[s]), np.sign(labels[r] - labels[s])
    comparable = float(np.count_nonzero(a) * np.count_nonzero(b)) ** 0.5
    return float(np.dot(a, b) / comparable) if comparable else None


def ranking_metrics(predicted: dict, target: dict) -> dict:
    keys = sorted(predicted.keys() & target.keys())
    if len(keys) < 2:
        return {"n": len(keys), "ndcg_at_10": None, "tau_b": None}
    a = np.asarray([predicted[key] for key in keys], dtype=np.float64)
    b = np.asarray([target[key] for key in keys], dtype=np.float64)
    return {"n": len(keys), "ndcg_at_10": ndcg(a, b), "tau_b": kendall_b(a, b)}


def percentile(values: dict[str, float]) -> dict[str, float]:
    sorted_ = np.sort(list(values.values()))
    return {
        key: float(
            np.searchsorted(sorted_, value, "left") + np.searchsorted(sorted_, value, "right")
        )
        / (2 * len(sorted_))
        for key, value in values.items()
    }


def api_metrics(origin: dict, root: Path, cohort: set[str], model: str) -> dict:
    """Recover measured network durations from the receipt of the actual paid call."""
    chosen = [origin[(key, model)] for key in sorted(cohort) if (key, model) in origin]
    old = Path(read(root / V3 / "review_batch.json")["previous_work"])
    costs, wall, reused = [], [], 0
    for receipt in chosen:
        if receipt["origin"] == "reused":
            reused += 1
            uid = receipt["client_request_id"]
            if not re.fullmatch(r"[0-9a-f-]{36}", uid):
                raise ValueError("Unsafe receipt identifier")
            source = old / "labeling_receipts" / (uid + ".json")
            costs.append(receipt["historical_cost_nusd"] / NANO)
            if not source.is_file() or digest(source) != receipt["historical_receipt_sha256"]:
                continue
            prior = read(source)
            if prior["response_id"] != receipt["response_id"]:
                raise ValueError("Reused receipt points to a different paid response")
            receipt = prior
        else:
            costs.append(receipt["cost_nusd"] / NANO)
        if {"finished_utc", "started_utc"} <= receipt.keys():
            delta = (
                datetime.fromisoformat(receipt["finished_utc"])
                - datetime.fromisoformat(receipt["started_utc"])
            ).total_seconds()
            if delta >= 0:
                wall.append(1000 * delta)
    return {
        "latency_ms": {
            "n": len(wall),
            "p50_ms": float(np.median(wall)) if wall else None,
            "p95_ms": float(np.percentile(wall, 95)) if wall else None,
        },
        "support": len(chosen),
        "reused_original_paid_receipts": reused,
        "mean_usd_per_window": sum(costs) / len(costs) if costs else None,
        "costed_calls": len(costs),
    }


def _local_gate(item: dict) -> tuple[bool, float]:
    return (
        item["kind"] == "candidate" or bool(item.get("in_candidate")),
        item["features_vector"]["local_score"],
    )


def read_human(work: Path, import_path: Path | None) -> tuple[dict, dict, dict]:
    manifest = read(work / "human_blind_manifest.json")
    clips = {case["id"]: case for case in manifest["clips"]}
    chunk_ids = {case["chunk_id"] for case in clips.values()}
    if len(clips) != len(manifest["clips"]) or len(chunk_ids) != len(clips):
        raise ValueError("The blind manifest must bind each clip and source window once")
    import_path = import_path or (work / "human_ratings.csv")
    receipt = {
        "status": "awaiting_actual_ratings",
        "pack_size": len(clips),
        "reviewed_count": 0,
        "group_counts": {},
        "clips": [],
        "pack_sha256": manifest["sha256"],
    }
    if not import_path.is_file():
        return {}, {}, receipt
    ratings = {}
    match_relevance = {}
    reviewed = []
    seen = set()
    with import_path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        header = tuple(reader.fieldnames or ())
        if header not in {RATING_FIELDS, ("clip_id", "score_1_to_10")}:
            raise ValueError("Use the human review rating template")
        score_field = header[1]
        for entry in reader:
            clip_id = entry["clip_id"]
            if clip_id not in clips or clip_id in seen:
                raise ValueError("Each blind clip ID must be known and occur at most once")
            seen.add(clip_id)
            score_text = (entry[score_field] or "").strip()
            group = (entry.get("review_group") or "").strip()
            if group not in {"", "match", "practice", "idle"}:
                raise ValueError("Unknown human review group")
            if not score_text and not group:
                continue
            case = clips[clip_id]
            chunk = case["chunk_id"]
            score = float(score_text) if score_text else None
            if score is not None:
                if not 0 <= score <= 10:
                    raise ValueError("Human scores must be in the range 0 to 10")
                ratings[chunk] = score
            if group in {"practice", "idle"}:
                match_relevance[chunk] = 0.0
            elif group == "match" and score is not None:
                match_relevance[chunk] = score
            reviewed.append(
                dict(case, score=score, group=group or None, note=(entry.get("note") or "").strip())
            )
    receipt.update(
        status="received" if len(reviewed) == len(clips) else "partial",
        reviewed_count=len(reviewed),
        rating_sha256=digest(import_path),
        group_counts=dict(Counter(row["group"] for row in reviewed if row["group"])),
        clips=reviewed,
    )
    return ratings, match_relevance, receipt


def table(
    root: Path,
    work: Path,
    corpus: dict,
    new: list[dict],
    rally: dict,
    rank: dict,
    human_path: Path | None = None,
) -> dict:
    val = {x["chunk_id"]: x for x in corpus["split"]["val"]}
    base = {(r["chunk_id"], r["model_tier"]): r for r in corpus["base"]}
    for row in new:
        base.setdefault((row["chunk_id"], row["model_tier"]), row)
    scores = {
        HEURISTIC: {k: _local_gate(corpus["items"][k])[1] for k in val},
        STUDENT: {k: rank[k] for k in val},
    }
    decisions = {
        HEURISTIC: {k: _local_gate(corpus["items"][k])[0] for k in val},
        STUDENT: {k: rally[k]["is_rally"] for k in val},
    }
    for teacher in (SOL, ASTRA):
        scores[teacher] = {
            k: base[(k, teacher)]["highlight_score"] for k in val if (k, teacher) in base
        }
        decisions[teacher] = {k: base[(k, teacher)]["is_rally"] for k in scores[teacher]}
    common = set.intersection(*(set(mapping) for mapping in scores.values()))
    human, human_match, human_receipt = read_human(work, human_path)
    reviewed = {r["chunk_id"]: r["group"] for r in human_receipt["clips"]}
    if reviewed.keys() - val.keys():
        raise ValueError("The human review must use the original holdout")
    shifts = Counter()
    for key, row in val.items():
        a, b = decisions[HEURISTIC][key], decisions[STUDENT][key]
        if a != b:
            change = (
                ("rally_recovered" if b else "rally_new_miss")
                if row["is_rally"]
                else ("negative_included" if b else "negative_removed")
            )
            shifts[change] += 1
    evaluation = {
        "n_expected": len(val),
        "n_common": len(common),
        "original_ref_counts": {
            "rally": sum(x["is_rally"] for x in val.values()),
            "non_rally": sum(not x["is_rally"] for x in val.values()),
            "by_teacher": {
                m: sum(x["model_tier"] == m for x in val.values()) for m in (SOL, ASTRA)
            },
        },
        "n_teacher_agreement": sum(decisions[SOL][k] == decisions[ASTRA][k] for k in common),
        "rally_decision_changes_vs_heuristic": dict(shifts),
        "Astra_ref_evaluation": ranking_metrics(scores[STUDENT], scores[ASTRA]),
        "human_ref_evaluation": dict(human_receipt, **ranking_metrics(scores[STUDENT], human)),
        "human_match_evaluation": ranking_metrics(scores[STUDENT], human_match),
        "top10_overlap": {},
        "rows": {},
    }
    live = read_ledger(work / "openai")
    origin = {
        (r["chunk_id"], r["model"]): r
        for r in live
        if r["status"] == "completed" and r["chunk_id"] in val
    }
    for r in read_ledger(root / V3):
        key = r["chunk_id"], r["model"]
        if key[0] in val and r["status"] == "completed":
            origin[key] = r
    latency_student = read(work / "rally_metrics.json")["latency"]
    latency_rank = read(work / "rank_metrics.json")["inference_latency_ms"]
    local_items = np.asarray([corpus["items"][k] for k in sorted(val)], dtype=object)
    local_latency = measure(_local_gate, local_items)
    ranking_sets = {}
    for model in MODELS:
        keys = sorted(decisions[model])
        expected = np.asarray([val[key]["is_rally"] for key in keys], dtype=bool)
        found = np.asarray([decisions[model][key] for key in keys], dtype=bool)
        flags = {k for k, v in decisions[model].items() if v}
        top = [
            row["chunk_id"]
            for row in choose_distinct(
                [corpus["items"][key] for key in ordered(scores[model], flags & common)], 10
            )
        ]
        ranking_sets[model] = set(top)
        if model in (SOL, ASTRA):
            perf = api_metrics(origin, root, set(keys), model)
        else:
            perf = {
                "latency_ms": local_latency if model == HEURISTIC else latency_student,
                "mean_usd_per_window": 0.0,
                "support": len(keys),
            }
            if model == STUDENT:
                perf["ranker_latency_ms"] = latency_rank
        result = dict(perf, **confusion(expected, found), top10=top)
        if keys and len(common) != len(keys):
            ordered_common = sorted(common)
            result["joint_matrix"] = confusion(
                np.asarray([val[key]["is_rally"] for key in ordered_common], dtype=bool),
                np.asarray([decisions[model][key] for key in ordered_common], dtype=bool),
            )
        result["ranking_vs_astra"] = ranking_metrics(scores[model], scores[ASTRA])
        result["ranking_vs_human"] = ranking_metrics(scores[model], human)
        result["ranking_vs_human_match"] = ranking_metrics(scores[model], human_match)
        result["human_blind_top10_groups"] = dict(
            Counter(
                reviewed[k]
                for k in ordered(scores[model], flags & reviewed.keys())[:10]
                if reviewed[k] is not None
            )
        )
        evaluation["rows"][model] = result
    evaluation["top10_overlap"] = {
        first: {second: len(a & b) for second, b in ranking_sets.items()}
        for first, a in ranking_sets.items()
    }
    return evaluation
