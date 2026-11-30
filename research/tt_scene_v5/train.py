"""Fit and compare the three cascades in honest, nested capture-day folds."""

import argparse
import os
import shutil
from collections import Counter
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pingpong_highlight.pipeline import scene_cadence, scene_pose
from pingpong_highlight.pipeline import scene_ranker as runtime
from research.tt_highlights_v1.common import digest, read, save
from research.tt_scene_v4 import features as v4_features
from research.tt_scene_v4 import model as v4_model
from research.tt_scene_v4 import train as v4
from research.tt_scene_v5 import corpus, prepare, reference
from research.tt_v3_student import (
    corpus as prior,
)
from research.tt_v3_student import (
    evaluate,
    ranking,
)
from research.tt_v3_student import (
    model as v3_model,
)
from research.tt_v3_student import (
    train as v3,
)

SEED = 20261130
MATCH_MINIMUM = 0.75
DRILL_MAXIMUM = 0.20
RESCUED_MINIMUM = 5
RANK_TRIALS = (
    ("linear", 0, None),
    (
        "motion",
        16,
        (
            0,
            2,
            3,
            4,
            8,
            9,
            18,
            19,
            20,
            21,
            24,
            25,
            26,
            27,
            28,
            29,
            30,
            31,
            32,
            35,
            36,
            37,
            40,
        ),
    ),
)


def scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    low, center, high = np.quantile(x, [0.10, 0.50, 0.90], axis=0)
    spread = np.maximum((high - low) / 2.56, np.maximum(x.std(axis=0) / 4, 1e-4))
    return center.astype(np.float32), spread.astype(np.float32)


def dense(inputs: int, hidden: int, outputs: int) -> nn.Sequential:
    if hidden:
        return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, outputs))
    return nn.Sequential(nn.Linear(inputs, outputs))


def portable(net: nn.Sequential, center: np.ndarray, scale: np.ndarray) -> dict:
    layout = {"center": center, "scale": scale}
    for i, layer in enumerate(x for x in net if isinstance(x, nn.Linear)):
        layout[f"W{i}"] = layer.weight.detach().cpu().numpy().copy()
        layout[f"b{i}"] = layer.bias.detach().cpu().numpy().copy()
    return layout


def fit_scene(x, y, rows, device, seed):
    torch.manual_seed(seed)
    center, scale = scaler(x)
    normal = runtime.scale_inputs(x, center, scale)
    xv = torch.as_tensor(normal, device=device)
    yv = torch.as_tensor(y, device=device)
    class_counts = np.bincount(y, minlength=3).clip(1)
    captures = Counter((r["session_id"], int(t)) for r, t in zip(rows, y, strict=True))
    weight = np.asarray(
        [
            r["label_weight"]
            / (class_counts[t] ** 0.69 * captures[r["session_id"], int(t)] ** 0.28)
            for r, t in zip(rows, y, strict=True)
        ],
        np.float32,
    )
    weights = torch.as_tensor(weight / weight.mean(), device=device)
    head = dense(x.shape[1], 12, 3).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.021, weight_decay=0.08)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(86):
        perturb = torch.randn(xv.shape, generator=rng).to(device) * 0.065
        loss = (F.cross_entropy(head(xv + perturb), yv, reduction="none") * weights).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return portable(head, center, scale)


def outcomes(accepted, target, valid) -> dict:
    values = {}
    for i, name in enumerate(runtime.CLASSES):
        truth = valid & (target == i)
        found = int(np.sum(accepted & truth))
        n = int(np.sum(truth))
        values[name] = {"accepted": found, "n": n, "rate": found / n if n else None}
    return values


def fit_cadence(values, regularity, target, rows) -> tuple[dict, float]:
    weight = np.asarray([r["label_weight"] for r in rows], dtype=np.float32)
    old = v4.scene_fit(values, target, weight, 12, "cpu", v4.SEED)
    calibrated = regularity[(target == 0) & np.isfinite(regularity)]
    cutoff = float(np.quantile(calibrated, 0.05)) if len(calibrated) >= 5 else 0.0
    return {
        "center": old["center"],
        "scale": old["scale"],
        "W0": old["hidden_weight"],
        "b0": old["hidden_bias"],
        "W1": old["output_weight"],
        "b1": old["output_bias"],
    }, cutoff


def tune(x, cadence, regularity, y, rows, device, seed, session_order) -> tuple[dict, dict]:
    sessions = np.asarray([r["session_id"] for r in rows])
    measured = np.asarray([r["benchmark"] for r in rows], bool)
    inner = np.full((len(rows), 3), np.nan, np.float32)
    restricted = np.zeros(len(rows), dtype=bool)
    for i, session in enumerate(session_order):
        test = sessions == session
        if not test.any() or len(set(y[~test])) != 3:
            continue
        train = [r for r, take in zip(rows, ~test, strict=True) if take]
        parameters = fit_scene(x[~test], y[~test], train, device, SEED + i)
        auxiliary, cutoff = fit_cadence(cadence[~test], regularity[~test], y[~test], train)
        inner[test] = runtime.probabilities(parameters, x[test])
        restricted[test] = runtime.cadence_veto(auxiliary, cadence[test], regularity[test], cutoff)
    valid = measured & np.isfinite(inner).all(axis=1)
    if not np.any(valid & (y == 0)) or not np.any(valid & (y == 1)):
        raise ValueError("V5 needs labeled match and drill examples in inner held-out sessions")
    best = None
    for threshold in np.arange(0.34, 0.82, 0.04):
        for margin in (0.0, 0.035, 0.07, 0.14):
            allowed = runtime.match_policy(inner, threshold, margin) & ~restricted
            counts = outcomes(allowed, y, valid)
            match, drill = counts["match_play"]["rate"], counts["warm_up_drill"]["rate"]
            idle = counts["idle"]["rate"] or 0.0
            deficit = max(0.0, MATCH_MINIMUM - match) + max(0.0, drill - DRILL_MAXIMUM)
            grade = (deficit == 0, -deficit, match - drill - 0.25 * idle, -threshold)
            settings = {"threshold": float(threshold), "margin": margin, "inner": counts}
            if best is None or grade > best[0]:
                best = grade, settings
    cadence_head, cutoff = fit_cadence(cadence, regularity, y, rows)
    settings = best[1]
    return {
        "scene": fit_scene(x, y, rows, device, seed),
        "cadence": cadence_head,
        "cadence_cutoff": cutoff,
        "threshold": settings["threshold"],
        "margin": settings["margin"],
    }, settings | {"cadence_cutoff": cutoff}


def fit_rank(x, rows, device, seed, trial):
    ids = [
        i
        for i, r in enumerate(rows)
        if r["scene_type"] == "match_play" and r["quality"] is not None
    ]
    targets = np.asarray([rows[i]["quality"] for i in ids], dtype=np.float32)
    center, scale = scaler(x[ids])
    _, hidden, columns = trial
    pair = [
        (a, b) for a, b in zip(*np.where(targets[:, None] - targets[None, :] >= 0.65), strict=True)
    ]
    if not pair:
        raise ValueError("An outer training fold has no match-only margin pairs")
    torch.manual_seed(seed)
    network = dense(x.shape[1], hidden, 1).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.015, weight_decay=0.15)
    values = runtime.scale_inputs(x[ids], center, scale)
    kept = np.ones(x.shape[1], dtype=bool)
    if columns is not None:
        kept[:] = False
        kept[list(columns)] = True
    values[:, ~kept] = 0
    xv = torch.as_tensor(values, device=device)
    ref = torch.as_tensor((targets - 5.5) / 2.0, device=device)
    pairs = torch.as_tensor(pair, dtype=torch.long, device=device)
    recordings = [rows[i]["session_id"] for i in ids]
    counts = Counter(recordings)
    groups = np.asarray([counts[session] ** -0.50 for session in recordings])
    a, b = np.asarray(pair).T
    separation = np.clip((targets[a] - targets[b]) / 2, 0.4, 2.5)
    weight = torch.as_tensor(
        separation * np.sqrt(groups[a] * groups[b]), dtype=torch.float32, device=device
    )
    one = torch.ones(len(pair), device=device)
    loss_fn = nn.MarginRankingLoss(margin=0.40, reduction="none")
    for _ in range(90):
        pred = network(xv).flatten()
        errors = loss_fn(pred[pairs[:, 0]], pred[pairs[:, 1]], one)
        loss = (errors * weight).sum() / weight.sum() + 0.25 * F.smooth_l1_loss(pred, ref)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    artifact = portable(network, center, scale)
    artifact["W0"][:, ~kept] = 0
    return artifact, len(pair)


def tune_rank(x, rows, device, seed) -> tuple[dict, dict]:
    observed = np.array(
        [r["scene_type"] == "match_play" and r["quality"] is not None for r in rows], bool
    )
    sessions = np.asarray([r["session_id"] for r in rows])
    truths = np.array([r["quality"] or 0.0 for r in rows])
    trials = {}
    for trial in RANK_TRIALS:
        name = trial[0]
        outcomes = []
        for i, session in enumerate(sorted(set(sessions))):
            train = sessions != session
            holdout = ~train & observed
            labels = truths[train & observed]
            if holdout.sum() < 2 or len(labels) < 2 or np.ptp(labels) < 0.65:
                continue
            training = [r for r, take in zip(rows, train, strict=True) if take]
            rank, _ = fit_rank(x[train], training, device, seed + i + 1, trial)
            result = evaluate.ndcg(runtime.mlp(rank, x[holdout])[:, 0], truths[holdout])
            if result is not None:
                outcomes.append(result)
        trials[name] = float(np.mean(outcomes)) if outcomes else 0.0
    best = max(RANK_TRIALS, key=lambda trial: (trials[trial[0]], -trial[1]))
    weights, pairs = fit_rank(x, rows, device, seed, best)
    return weights, {"chosen": best[0], "inner_ndcg_matches": trials, "pairs": pairs}


def old_pair_targets(rows):
    entries = [x for x in rows if x["legacy_quality"] is not None]
    pairs = [
        dict(preferred=a["chunk_id"], other=b["chunk_id"], type="highlight_over_short")
        for a in entries
        for b in entries
        if a["legacy_quality"] >= b["legacy_quality"] + 1.0
    ]
    rng = np.random.default_rng(SEED)
    return [pairs[i] for i in rng.permutation(len(pairs))[:540]]


def baselines(root, x0, raw, local, rows, train, hold, device):
    previous = read(root / v4_features.WORK / "training_receipt.json")["calibration"]["chosen"]
    training = [rows[i] for i in train]
    scene = np.asarray([runtime.CLASSES.index(r["scene_type"]) for r in training], dtype=np.int64)
    coarse = v3._fit(x0[train], scene != 2, device, v3.SEED)
    probabilities = v3_model.sigmoid(v3_model.forward(coarse, x0[hold]))
    sessions = np.asarray([r["session_id"] for r in training])
    fold_bases = []
    for date in sorted(set(sessions)):
        inner = sessions == date
        labels = scene != 2
        if not (labels[inner].any() and (~labels[inner]).any() and labels[~inner].any()):
            continue
        inner_fit = v3._fit(x0[train][~inner], labels[~inner], device, v3.SEED)
        p = v3_model.sigmoid(v3_model.forward(inner_fit, x0[train][inner]))
        fold_bases.append(float(np.quantile(p[labels[inner]], 0.05)))
    base_threshold = min(fold_bases) if fold_bases else 0.50
    pass3 = probabilities >= base_threshold
    pairs = old_pair_targets(training)
    base_rank, _ = ranking._fit(pairs, raw, coarse, device)
    score3 = np.where(pass3, 10 * v3_model.sigmoid(v3_model.forward(base_rank, x0[hold])), 0)
    x4 = v4_model.scene_inputs(local, x0, previous["variant"])
    weight = np.asarray([r["label_weight"] for r in training], np.float32)
    classify = v4.scene_fit(x4[train], scene, weight, previous["hidden"], device, v4.SEED)
    prob4 = v4_model.scene_probabilities(classify, x4[hold])
    a, b = ([local[i] for i in idx] for idx in (train, hold))
    evidence = v4_model.scene_evidence(b, v4.scene_guards(a, scene))
    predict4, pass4, _ = v4_model.gated_scenes(prob4, previous["threshold"], evidence)
    rank4, _ = v4.fit_ranker(
        root,
        [r | {"highlight_score": r["quality"]} for r in training],
        a,
        x0[train],
        device,
        fold_baseline=base_rank,
    )
    score4 = np.zeros(len(hold), float)
    if pass4.any():
        quality_x = v4_model.quality_features([r for r, take in zip(b, pass4, strict=True) if take])
        score4[pass4] = v4_model.match_quality(rank4, quality_x, x0[hold][pass4])
    return (pass3, score3), (pass4, score4, predict4)


def fold_summary(pred: list[dict], version: str) -> dict:
    truth = np.asarray([runtime.CLASSES.index(r["scene_type"]) for r in pred])
    assert all(r["benchmark"] for r in pred)
    found = np.asarray([r[version]["admitted"] for r in pred], bool)
    counts = outcomes(found, truth, np.ones(len(pred), dtype=bool))
    targets = {
        r["chunk_id"]: r["quality"] if r["scene_type"] == "match_play" else 0
        for r in pred
        if r["scene_type"] != "match_play" or r["quality"] is not None
    }
    ndcg = evaluate.ranking_metrics({r["chunk_id"]: r[version]["score"] for r in pred}, targets)
    return {"scene": counts, "ndcg": ndcg}


def original_cases(history: dict, predictions: list[dict]) -> dict:
    evaluated = {r["chunk_id"]: r for r in predictions}
    matches = [
        key
        for key in history["misses"]
        if key in evaluated
        and evaluated[key]["scene_type"] == "match_play"
        and evaluated[key]["v5"]["admitted"]
    ]
    drills = [
        key
        for key in history["drills"]
        if key in evaluated
        and evaluated[key]["scene_type"] == "warm_up_drill"
        and not evaluated[key]["v5"]["admitted"]
    ]
    if len(history["drills"]) != 4:
        raise ValueError("V5 requires the four original misclassified practices")
    return {
        "rescued_matches": sorted(matches),
        "excluded_drills": sorted(drills),
        "targets_met": len(matches) >= RESCUED_MINIMUM and len(drills) == len(history["drills"]),
    }


def studio_features(work, manifest, records, names):
    pose_file = work / "v5_studio_pose_features.npz"
    proof = read(pose_file.with_suffix(".json"))
    if (
        proof["schema"] != scene_pose.VERSION
        or proof["model_sha256"] != scene_pose.WEIGHT_SHA256
        or proof["sha256"] != digest(pose_file)
        or proof["reference_sha256"] != digest(work / "merged_reference.jsonl")
        or proof["source_manifest_sha256"] != digest(work / "source_manifest.json")
    ):
        raise ValueError("Studio pose features disagree with the original and reference receipts")
    with np.load(pose_file, allow_pickle=False) as packed:
        pose = dict(zip(packed["ids"], packed["values"], strict=True))
    if set(pose) != set(names) or proof["feature_rows"] != len(names):
        raise ValueError("Studio pose features do not cover the reference windows")
    peaks = {}
    cadence_hashes = {}
    for video in sorted({r["video_id"] for r in records}):
        filename = work / "cadence" / f"{video}.npz"
        identity = {
            "source_sha256": manifest["sources"][video]["sha256"],
            "schema": scene_cadence.VERSION,
        }
        if not prepare.valid_cache(filename, identity):
            raise ValueError(f"Studio cadence input is absent for {video}")
        with np.load(filename, allow_pickle=False) as packed:
            peaks[video] = packed["peaks"]
        cadence_hashes[video] = digest(filename)
    rhythm = []
    for row in records:
        video = row["video_id"]
        start, end = (row["timestamps"][bound] for bound in ("start", "end"))
        rhythm.append(
            scene_cadence.window(peaks[video], start, end, manifest["sources"][video]["duration"])
        )
    cadence, regularity = zip(*rhythm, strict=True)
    return (
        np.stack([pose[key] for key in names]),
        np.stack(cadence),
        np.asarray(regularity),
        {"pose_sha256": proof["sha256"], "cadence_sha256": cadence_hashes},
    )


def install_pose_model(weights: Path, destination: Path) -> None:
    if destination.exists():
        if digest(destination) != scene_pose.WEIGHT_SHA256:
            raise ValueError("Existing Studio pose weights differ from the validated model")
        return
    if digest(weights) != scene_pose.WEIGHT_SHA256:
        raise ValueError("Studio pose installation source differs from the validated model")
    with TemporaryDirectory(dir=destination.parent) as staging:
        stage = Path(staging) / destination.name
        with stage.open("wb") as target, weights.open("rb") as source:
            shutil.copyfileobj(source, target)
            target.flush()
            os.fsync(target.fileno())
        if digest(stage) != scene_pose.WEIGHT_SHA256:
            raise ValueError("Studio pose model copy did not verify")
        stage.replace(destination)


def run(root: Path, device: str, pose_weights: Path | None = None) -> dict:
    manifest = corpus.source_manifest(root)
    work = root / corpus.WORK
    windows = read(work / "candidate_windows.json")
    archived = read(work / "feature_receipt.json")
    if (
        digest(work / "v5_features.npz") != archived["id_features_sha256"]
        or digest(work / "candidate_windows.json") != archived["items_sha256"]
    ):
        raise ValueError("V5 feature evidence changed")
    records, sources = reference.labeled(root, windows)
    model_inputs = read(work / "model_feature_receipt.json")
    model_features = work / "v5_context_features.npz"
    if (
        model_inputs["parent_feature_receipt_sha256"] != digest(work / "feature_receipt.json")
        or digest(model_features) != model_inputs["model_features_sha256"]
    ):
        raise ValueError("V5 inferred context features disagree with the frozen study")
    with np.load(model_features, allow_pickle=False) as npz:
        local_vec = dict(zip(npz["ids"], npz["values"], strict=True))
    names = [r["chunk_id"] for r in records]
    raw, local_legacy = reference.legacy(root, windows, set(names))
    x = np.stack([local_vec[key] for key in names])
    pose, cadence, regularity, studio_inputs = studio_features(work, manifest, records, names)
    scene_x = np.column_stack((x, pose))
    session_order = sorted(manifest["sessions"])
    x0 = np.stack([raw[key] for key in names])
    l0 = [local_legacy[key] for key in names]
    y = np.asarray([runtime.CLASSES.index(r["scene_type"]) for r in records], dtype=np.int64)
    predictions = []
    fold_results = {}
    for n, (session, train, hold) in enumerate(corpus.folds(records, manifest)):
        hold = [i for i in hold if records[i]["benchmark"]]
        training = [records[i] for i in train]
        mask, chosen = tune(
            scene_x[train],
            cadence[train],
            regularity[train],
            y[train],
            training,
            device,
            SEED + 17 * n,
            session_order,
        )
        rank, rank_fit = tune_rank(x[train], training, device, SEED + n)
        v5 = runtime.predict(
            mask | {"rank": rank},
            x[hold],
            pose=pose[hold],
            cadence=cadence[hold],
            regularity=regularity[hold],
        )
        (pass3, q3), (pass4, q4, scene4) = baselines(
            root, x0, raw, l0, records, train, hold, device
        )
        local_rows = []
        for i, index in enumerate(hold):
            local_rows.append(
                records[index]
                | {
                    "v3": {"admitted": bool(pass3[i]), "score": float(q3[i])},
                    "v4": {
                        "admitted": bool(pass4[i]),
                        "score": float(q4[i]),
                        "scene": runtime.CLASSES[scene4[i]],
                    },
                    "v5": {
                        "admitted": bool(v5.admitted[i]),
                        "score": float(v5.quality[i]),
                        "scene": runtime.CLASSES[v5.scene[i]],
                        "match_prob": float(v5.probabilities[i, 0]),
                        "cadence_filtered": bool(v5.cadence_filtered[i]),
                    },
                }
            )
        fold_results[session] = {
            "train_sessions": sorted({r["session_id"] for r in training}),
            "thresholds": chosen,
            "train_pairs": rank_fit["pairs"],
            "rank_fit": rank_fit,
            **{v: fold_summary(local_rows, v) for v in ("v3", "v4", "v5")},
        }
        predictions.extend(local_rows)
        print(session, len(hold), fold_results[session]["v5"]["scene"], flush=True)

    aggregate = {v: fold_summary(predictions, v) for v in ("v3", "v4", "v5")}
    for v in aggregate:
        aggregate[v]["ndcg_fold_macro"] = float(
            np.mean(
                [
                    f[v]["ndcg"]["ndcg_at_10"]
                    for f in fold_results.values()
                    if f[v]["ndcg"]["ndcg_at_10"] is not None
                ]
            )
        )
    stage = aggregate["v5"]["scene"]
    rates_met = (
        stage["match_play"]["rate"] >= MATCH_MINIMUM
        and stage["warm_up_drill"]["rate"] <= DRILL_MAXIMUM
    )
    anchor_cases = original_cases(read(work / "v4_exact_replay.json"), predictions)
    accepted = rates_met and anchor_cases["targets_met"]
    scene, selected = tune(
        scene_x,
        cadence,
        regularity,
        y,
        records,
        device,
        SEED,
        session_order,
    )
    rank, rank_fit = tune_rank(x, records, device, SEED)
    final = scene | {
        "rank": rank,
        "loso_accepted": accepted,
        "loso_folds": len(fold_results),
        "loso_match_recall": stage["match_play"]["rate"],
        "loso_drill_rate": stage["warm_up_drill"]["rate"],
        "loso_rescued_matches": len(anchor_cases["rescued_matches"]),
        "loso_excluded_original_drills": len(anchor_cases["excluded_drills"]),
    }
    sources = list(manifest["sources"].values())
    geometry = read(work / "geometry.json")
    final.update(
        geometry_sha=np.asarray([s["sha256"] for s in sources]),
        geometry_size=np.asarray([s["size"] for s in sources], dtype=np.int64),
        geometry_points=np.asarray([geometry[s["video_id"]]["corners"] for s in sources]),
        source_audio_stats=np.asarray(
            [
                (
                    archived["source_stats"][s["video_id"]]["recording_center_dbfs"],
                    archived["source_stats"][s["video_id"]]["pooled_session_z_scale_db"],
                )
                for s in sources
            ]
        ),
    )
    checkpoint = root / corpus.WEIGHTS if accepted else work / "v5_scene_ranker_candidate.npz"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if accepted:
        install_pose_model(
            pose_weights or work / "model-cache" / scene_pose.FILENAME,
            checkpoint.with_name(scene_pose.FILENAME),
        )
    v4_features.save_arrays(checkpoint, **runtime.artifact_fields(final))
    runtime.load(checkpoint, require_acceptance=accepted)
    prior.save_jsonl(work / "loso_predictions.jsonl", predictions)
    result = {
        "training_device": torch.cuda.get_device_name() if device == "cuda" else device,
        "folds": fold_results,
        "aggregate": aggregate,
        "acceptance": accepted,
        "acceptance_rates": rates_met,
        "original_cases": anchor_cases,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest(checkpoint),
        "predictions_sha256": digest(work / "loso_predictions.jsonl"),
        "training_pairs": rank_fit["pairs"],
        "training_rank": rank_fit,
        "studio_feature_receipt": studio_inputs,
        "training_thresholds": selected,
        "reference": sources,
    }
    save(work / "evaluation_receipt.json", result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--pose-weights", type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("The V5 objective requires a verified local CUDA device")
    root = args.root.resolve()
    with (root / corpus.WORK / "train.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        result = run(root, args.device, args.pose_weights)
    print("accepted", result["acceptance"], result["aggregate"]["v5"], flush=True)


if __name__ == "__main__":
    main()
