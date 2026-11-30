"""Fit and test the camera fallback without sharing labels across held-out dates."""

import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from pingpong_highlight.pipeline import scene_cadence, scene_global, scene_ranker, scene_vision
from research.tt_highlights_v1.common import digest, read, save
from research.tt_scene_v4.features import save_arrays
from research.tt_scene_v5 import corpus, prepare, train
from research.tt_scene_v5_1 import pilot, reviews
from research.tt_scene_v5_1.prepare import FEATURES_FILE, STANCE_FILE
from research.tt_v3_student.corpus import ASTRA, SOL, jsonl, save_jsonl

WEIGHTS = Path("data/models/v5_1_scene_ranker.npz")
MATCH_MINIMUM = 0.80
DRILL_MAXIMUM = 0.10
TARGET_DATE = reviews.SESSION
TRIALS = ((0, 1.3), (12, 1.3), (0, 1.8), (12, 1.8))
PRACTICE_FEATURES = (
    "excess_impact_rate",
    "interval_variability",
    "relative_interval_variability",
    "longest_impact_streak",
    "first_impact_pause",
    "long_gap_fraction",
    "flow_direction_entropy",
    "angular_repetition",
    "angular_pause_share",
    "relative_angular_activity",
    "long_context_exchange_run",
    "long_context_steady_bin_share",
    "long_context_reset_rate",
    "long_context_interval_mad",
    "candidate_reset_differential",
)


def _paired_labels(root, plan, raw, stage, *, borderline=False):
    proof = read(root / reviews.WORK / stage / "stage_result.json")
    if proof["dataset_sha256"] != digest(raw):
        raise ValueError("The camera evidence changed after review")
    observations = defaultdict(dict)
    source = {r["chunk_id"]: r for r in plan["items"]}
    for row in jsonl(raw):
        key = row["chunk_id"]
        original = source[key]
        if (
            row["model_tier"] in observations[key]
            or row["video_id"] != original["video_id"]
            or row["timestamps"] != original["timestamps"]
            or row["source_sha256"] != original["source_sha256"]
            or row["session_id"] != TARGET_DATE
        ):
            raise ValueError("Camera label source, day, or interval mismatch")
        observations[key][row["model_tier"]] = row

    result = []
    for labels in observations.values():
        if labels.keys() != {SOL, ASTRA}:
            continue
        sol, astra = labels[SOL], labels[ASTRA]
        agreed = sol["scene_type"] == astra["scene_type"] and not sol["contextual_only"]
        if astra["scene_type"] not in scene_ranker.CLASSES or astra["contextual_only"]:
            continue
        if borderline:
            if not agreed or min(sol["confidence"], astra["confidence"]) < 0.70:
                continue
            # This pair was sampled near a boundary. Both independent judgments
            # must agree and its weight is limited by the weaker observation.
            weight = 0.65 * min(sol["confidence"], astra["confidence"])
        else:
            if astra["confidence"] < (0.80 if agreed else 0.93):
                continue
            weight = 0.90 if agreed else 0.55
        result.append(
            {
                name: astra[name]
                for name in (
                    "chunk_id",
                    "video_id",
                    "timestamps",
                    "session_id",
                    "scene_type",
                    "response_id",
                )
            }
            | dict(
                benchmark=False,
                label_weight=weight,
                quality=astra["highlight_score"],
                provenance=stage,
            )
        )
    if not result:
        raise ValueError("No source-anchored V5.1 augmentation labels available")
    return result


def _augmented(root, *, stance=False):
    rows = _paired_labels(
        root, reviews.augmentation_plan(root), reviews.augmentation_raw(root), reviews.AUGMENT
    )
    if stance:
        path = root / reviews.WORK / f"{reviews.DRILL_SUPPORT}_plan.json"
        rows += _paired_labels(
            root, read(path), root / reviews.DRILL_DATA, reviews.DRILL_SUPPORT, borderline=True
        )
    return rows


def _add_cadence(work, manifest, records):
    peaks = {}
    result = []
    for row in records:
        video = row["video_id"]
        source = manifest["sources"][video]
        if video not in peaks:
            path = work / "cadence" / f"{video}.npz"
            identity = {"schema": scene_cadence.VERSION, "source_sha256": source["sha256"]}
            if not prepare.valid_cache(path, identity):
                raise ValueError("V5.1 augmentation cadence input changed")
            with np.load(path, allow_pickle=False) as cache:
                peaks[video] = cache["peaks"]
        result.append(scene_cadence.window(peaks[video], *reviews.bounds(row), source["duration"]))
    values, regularity = zip(*result, strict=True)
    return np.stack(values), np.asarray(regularity)


def _practice_detector(values, target, rows, device, seed):
    active = target != 2
    values, target = values[active], target[active]
    count = values.shape[1] - scene_cadence.DIMENSION
    names = next(names for names in scene_global.FEATURE_SCHEMAS.values() if len(names) == count)
    primary = [i for i, name in enumerate(names) if name in PRACTICE_FEATURES or "_pair_" in name]
    secondary = list(range(count, values.shape[1]))
    ignored = np.ones(values.shape[1], dtype=bool)
    ignored[primary + secondary] = False
    center, spread = train.scaler(values)
    normal = scene_ranker.scale_inputs(values, center, spread)
    normal[:, ignored] = 0
    rows = [row for row, use in zip(rows, active, strict=True) if use]
    class_counts = np.bincount(target, minlength=2).clip(1)
    cohorts = Counter((row["session_id"], int(y)) for row, y in zip(rows, target, strict=True))
    weight = np.asarray(
        [
            row["label_weight"]
            / (class_counts[y] ** 0.8 * cohorts[row["session_id"], int(y)] ** 0.2)
            for row, y in zip(rows, target, strict=True)
        ],
        dtype=np.float32,
    )
    features = torch.as_tensor(normal, device=device)
    labels = torch.as_tensor(target, device=device)
    weights = torch.as_tensor(weight / weight.mean(), device=device)
    torch.manual_seed(seed)
    classifier = train.dense(values.shape[1], 0, 2).to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=0.025, weight_decay=0.18)
    for _ in range(72):
        errors = F.cross_entropy(classifier(features), labels, reduction="none")
        loss = (errors * weights).mean() + 0.05 * classifier[0].weight.square().sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    result = train.portable(classifier, center, spread)
    result["W0"][:, ignored] = 0
    return result


def _point_floor(values, ranks, candidate_matches, device, seed):
    held_scores = []
    for i, _, mask, subset, _, _ in ranks:
        accepted = mask & candidate_matches
        if not accepted.any():
            continue
        rank, _ = train.fit_rank(
            values[~mask], subset, device, seed + i, ("global_linear", 0, None)
        )
        held_scores.extend(scene_ranker.point_quality(rank, values[accepted]).tolist())
    # Preserve 95% of inner out-of-session, confirmed matches admitted by the
    # low-confidence camera route. Its cohort is smaller than the overall set.
    return float(np.quantile(held_scores, 0.05)) if len(held_scores) >= 20 else 0.0


def _fit(values, cadence, regularity, target, rows, routed, device, seed, practice, guard=False):
    sessions = np.asarray([r["session_id"] for r in rows])
    reference = np.asarray([r["benchmark"] for r in rows], dtype=bool)
    auxiliary = []
    combinations = np.column_stack((values, cadence))
    practice_scores = np.full(len(rows), np.nan, dtype=np.float32)
    for i, group in enumerate(sorted(set(sessions))):
        mask = sessions == group
        if len(set(target[~mask])) != 3:
            continue
        subset = [r for r, use in zip(rows, ~mask, strict=True) if use]
        head, cutoff = train.fit_cadence(cadence[~mask], regularity[~mask], target[~mask], subset)
        scores = scene_ranker.probabilities(head, cadence[mask], limit=6)
        auxiliary.append((i, group, mask, subset, scores, cutoff))
        if practice:
            model = _practice_detector(combinations[~mask], target[~mask], subset, device, seed + i)
            practice_scores[mask] = scene_ranker.probabilities(model, combinations[mask])[:, 1]
    best = None
    for hidden, audio_weight in TRIALS:
        visual = np.full((len(rows), 3), np.nan, dtype=np.float32)
        rhythm = np.full_like(visual, np.nan)
        cutoffs = np.zeros(len(rows), dtype=np.float32)
        for i, _, mask, subset, earlier, cutoff in auxiliary:
            head = pilot.fallback_head(
                values[~mask],
                target[~mask],
                subset,
                device,
                seed + i,
                hidden=hidden,
                audio_weight=audio_weight,
            )
            visual[mask] = scene_ranker.probabilities(head, values[mask])
            rhythm[mask], cutoffs[mask] = earlier, cutoff
        valid = reference & np.isfinite(visual).all(axis=1)
        if not (np.any(valid & (target == 0)) and np.any(valid & (target == 1))):
            raise ValueError("V5.1 inner folds require independently labeled match and drill rows")
        policies = []
        for mode in scene_ranker.FALLBACK_CADENCE_POLICIES:
            scores, veto = scene_ranker.fallback_policy(visual, rhythm, regularity, cutoffs, mode)
            policies.append((mode, 0.0, scores, veto))
        if practice:
            for cutoff in (0.64, 0.72, 0.80):
                policies.append(
                    (scene_ranker.PRACTICE_POLICY, cutoff, visual, practice_scores >= cutoff)
                )
        for mode, practice_cutoff, scores, veto in policies:
            for threshold in np.arange(0.33, 0.75, 0.04):
                for margin in (0.0, 0.06, 0.12):
                    admitted = scene_ranker.match_policy(scores, threshold, margin) & ~veto
                    outcomes = train.outcomes(admitted, target, valid)
                    routed_result = train.outcomes(admitted, target, valid & routed)
                    matches, drills, idle = (outcomes[k]["rate"] or 0 for k in scene_ranker.CLASSES)
                    camera_matches = routed_result["match_play"]["rate"]
                    camera_drills = routed_result["warm_up_drill"]["rate"]
                    matches = (
                        matches
                        if camera_matches is None
                        else 0.55 * matches + 0.45 * camera_matches
                    )
                    drills = (
                        drills if camera_drills is None else 0.55 * drills + 0.45 * camera_drills
                    )
                    deficit = max(0, MATCH_MINIMUM - matches) + max(0, drills - DRILL_MAXIMUM)
                    score = (deficit == 0, -deficit, matches - 1.2 * drills - 0.22 * idle)
                    if best is None or score > best[0]:
                        best = (
                            score,
                            dict(
                                threshold=float(threshold),
                                margin=margin,
                                cadence_policy=mode,
                                practice_threshold=practice_cutoff,
                                hidden=hidden,
                                audio_weight=audio_weight,
                                inner=outcomes,
                                inner_low_confidence=routed_result,
                            ),
                        )
                        accepted_matches = valid & routed & (target == 0) & admitted
    chosen = best[1]
    scene = pilot.fallback_head(
        values,
        target,
        rows,
        device,
        seed,
        hidden=chosen["hidden"],
        audio_weight=chosen["audio_weight"],
    )
    rhythm, cutoff = train.fit_cadence(cadence, regularity, target, rows)
    rank, pairs = train.fit_rank(values, rows, device, seed, ("global_linear", 0, None))
    model = dict(
        scene=scene,
        rank=rank,
        cadence=rhythm,
        cadence_cutoff=cutoff,
        **{name: chosen[name] for name in ("threshold", "margin", "cadence_policy")},
    )
    if guard:
        quality = _point_floor(values, auxiliary, accepted_matches, device, seed)
        model["minimum_point_quality"] = chosen["minimum_point_quality"] = quality
        chosen["point_quality_calibration_count"] = int(accepted_matches.sum())
    if chosen["cadence_policy"] == scene_ranker.PRACTICE_POLICY:
        model.update(
            practice=_practice_detector(combinations, target, rows, device, seed),
            practice_threshold=chosen["practice_threshold"],
        )
    return model, chosen | {"pairs": pairs}


def run(root, device, *, diagnostic=False, practice=False, core=False, stance=False, guard=False):
    if core and (practice or stance):
        raise ValueError("The practice refinement needs the long-context features")
    work = root / reviews.WORK
    previous = root / corpus.WORK
    manifest = corpus.source_manifest(root)
    records = jsonl(previous / "merged_reference.jsonl")
    support = [] if diagnostic else _augmented(root, stance=stance)
    reference_keys = {row["chunk_id"] for row in records}
    if any(row["chunk_id"] in reference_keys for row in support):
        raise ValueError("Augmentation duplicates the original benchmark cohort")
    filename, version = FEATURES_FILE, scene_global.VERSION
    if core:
        filename, version = "fallback_features.npz", scene_global.TRACE_VERSION
    elif stance:
        filename, version = STANCE_FILE, scene_global.STANCE_VERSION
    features = work / filename
    receipt = read(features.with_suffix(".json"))
    if (
        receipt["schema"] != version
        or receipt["sha256"] != digest(features)
        or receipt["reference_sha256"] != digest(previous / "merged_reference.jsonl")
        or (
            stance
            and receipt["drill_plan_sha256"] != digest(work / f"{reviews.DRILL_SUPPORT}_plan.json")
        )
    ):
        raise ValueError("V5.1 feature proof is invalid")
    with np.load(features, allow_pickle=False) as cache:
        vectors = dict(zip(cache["ids"], cache["values"], strict=True))
    old = {r["chunk_id"]: r for r in jsonl(previous / "loso_predictions.jsonl")}
    records += support
    x = np.stack([vectors[r["chunk_id"]] for r in records])
    y = np.asarray([scene_ranker.CLASSES.index(r["scene_type"]) for r in records])
    cadence, regularity = _add_cadence(previous, manifest, records)
    geometry = read(previous / "geometry.json")
    assessments = {
        video: scene_vision.assess_corners(np.asarray(value["corners"]), 1.0, "source-bound")
        for video, value in geometry.items()
    }
    routed = np.asarray([not assessments[r["video_id"]].use_geometry for r in records])
    fold_results = {}
    predictions = []
    for n, (day, fitting, held) in enumerate(corpus.folds(records, manifest)):
        fit_rows = [records[i] for i in fitting]
        if any(row["session_id"] == day for row in fit_rows):
            raise ValueError("Held-out capture day entered model fitting")
        held = [i for i in held if records[i]["benchmark"]]
        fallback, controls = _fit(
            x[fitting],
            cadence[fitting],
            regularity[fitting],
            y[fitting],
            fit_rows,
            routed[fitting],
            device,
            train.SEED + n * 17,
            practice,
            guard,
        )
        decision = scene_ranker.predict_global(fallback, x[held], cadence[held], regularity[held])
        measured = []
        for idx, i in enumerate(held):
            base = old[records[i]["chunk_id"]]
            applied = bool(routed[i])
            revision = (
                dict(
                    admitted=bool(decision.admitted[idx]),
                    score=float(decision.quality[idx]),
                    scene=scene_ranker.CLASSES[decision.scene[idx]],
                    match_prob=float(decision.probabilities[idx, 0]),
                    cadence_filtered=bool(decision.cadence_filtered[idx]),
                )
                if applied
                else base["v5"]
            )
            measured.append(
                base
                | {
                    "v5.1": revision
                    | {
                        "camera_fallback": applied,
                        "table_confidence": assessments[records[i]["video_id"]].confidence,
                    },
                }
            )
        values = train.fold_summary(measured, "v5.1")
        fold_results[day] = values | dict(
            controls=controls,
            training_dates=sorted({row["session_id"] for row in fit_rows}),
            augmentation_training=sum(not row["benchmark"] and row in support for row in fit_rows),
        )
        print(day, values["scene"], flush=True)
        predictions.extend(measured)

    aggregate = train.fold_summary(predictions, "v5.1")
    all_scene = aggregate["scene"]
    target_day = fold_results[TARGET_DATE]["scene"]["match_play"]
    accepted = (
        all_scene["match_play"]["rate"] >= MATCH_MINIMUM
        and all_scene["warm_up_drill"]["rate"] <= DRILL_MAXIMUM
        and target_day["n"] == 24
        and target_day["accepted"] >= 17
    )
    model, controls = _fit(
        x, cadence, regularity, y, records, routed, device, train.SEED, practice, guard
    )
    base_checkpoint = root / corpus.WEIGHTS
    scene_ranker.load(base_checkpoint)
    with np.load(base_checkpoint, allow_pickle=False) as arrays:
        exported = dict(arrays)
    exported.update(scene_ranker.fallback_fields(model))
    exported.update(
        model_version=scene_ranker.FALLBACK_MODEL_VERSION,
        loso_accepted=accepted and not diagnostic,
        loso_match_recall=all_scene["match_play"]["rate"],
        loso_drill_rate=all_scene["warm_up_drill"]["rate"],
        loso_20261128_total=target_day["n"],
        loso_20261128_accepted=target_day["accepted"],
    )
    prefix = "diagnostic" if diagnostic else "augmented"
    if stance:
        prefix = f"stance_{prefix}"
    elif not core:
        prefix = f"context_{prefix}"
    if practice:
        prefix += "_practice"
    if guard:
        prefix += "_point_guard_95"
    destination = (
        root / WEIGHTS if accepted and not diagnostic else work / f"{prefix}_candidate.npz"
    )
    save_arrays(destination, **exported)
    scene_ranker.load(destination, require_acceptance=accepted and not diagnostic)
    predicted = work / f"{prefix}_loso_predictions.jsonl"
    save_jsonl(predicted, predictions)
    status = dict(
        metrics=aggregate,
        folds=fold_results,
        accepted=accepted and not diagnostic,
        meets_thresholds=accepted,
        augmentation_count=len(support),
        augmentation_scenes=dict(Counter(row["scene_type"] for row in support)),
        fallback_fit=controls,
        checkpoint=str(destination),
        checkpoint_sha256=digest(destination),
        prediction_sha256=digest(predicted),
        base_checkpoint_sha256=digest(base_checkpoint),
    )
    save(work / f"{prefix}_evaluation.json", status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--practice-boundary", action="store_true")
    parser.add_argument("--core-features", action="store_true")
    parser.add_argument("--stance", action="store_true")
    parser.add_argument("--point-guard", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    result = run(
        args.root.resolve(),
        args.device,
        diagnostic=args.diagnostic,
        practice=args.practice_boundary,
        core=args.core_features,
        stance=args.stance,
        guard=args.point_guard,
    )
    print(result["metrics"], result["accepted"], flush=True)


if __name__ == "__main__":
    main()
