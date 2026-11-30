"""Measure blind-review outcomes, show every selection decision and audit the spend."""

import argparse
import json
import os
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

from research.tt_full_corpus import reviews
from research.tt_highlights_v1.common import digest, read, save, write_text
from research.tt_scene_v4 import features, model, review, support, train
from research.tt_v3_student import corpus as v3
from research.tt_v3_student import evaluate

REPORT = Path("reports/v4_scene_report.md")
SIGNALS = Path("reports/v4_scene_feature_analysis.md")
HUMAN_SCENES = {"match": "match_play", "practice": "drill", "idle": "idle"}
SCENE_NAMES = {"match_play": "比賽", "drill": "練球", "idle": "空檔"}
DECISIONS = {
    "admitted_match": "比賽機率通過門檻，進入第二級打分",
    "excluded_drill": "辨識為練球，比賽分數為 0",
    "excluded_idle": "辨識為空檔，比賽分數為 0",
    "below_match_threshold": "比賽機率低於門檻，比賽分數為 0",
    "persistent_periodic_exchange": "片段及前後擊球節奏過於規律，分入練球",
    "insufficient_acoustic_contrast": "擊球聲峰密度接近周邊背景，分入空檔",
}


def feature_draw(human: dict, signals: dict) -> tuple[list[dict], dict]:
    rows = []
    for case in human["clips"]:
        values = signals[case["chunk_id"]]
        rest = values["pre_serve_pause_proxy"] or {}
        rows.append(
            dict(
                case,
                scene_type=HUMAN_SCENES[case["group"]],
                rhythm_variance_sec2=values["rhythm"]["gap_variance_sec2"],
                context_variance_sec2=values["context_rhythm"]["gap_variance_sec2"],
                peak_density=values["rhythm"]["density"],
                context_density=values["context_rhythm"]["density"],
                hit_pair_count=values["rhythm"]["valid_intervals"],
                displacement_entropy=values["movement"]["entropy"],
                observed_steps=sum(values["movement"][s]["observations"] for s in ("near", "far")),
                pause_proxy_seconds=rest.get("quiet_gap_seconds"),
                pause_restart_sec=rest.get("restart_sec"),
            )
        )
    groups = {}
    for group in SCENE_NAMES:
        subset = [r for r in rows if r["scene_type"] == group]
        metrics = {}
        for field in ("rhythm_variance_sec2", "displacement_entropy", "pause_proxy_seconds"):
            data = [r[field] for r in subset if r[field] is not None]
            metrics[field] = {
                "n": len(data),
                "n_expected": len(subset),
                "p25": float(np.quantile(data, 0.25)) if data else None,
                "median": float(np.median(data)) if data else None,
                "p75": float(np.quantile(data, 0.75)) if data else None,
            }
        groups[group] = metrics
    return rows, groups


def number(value, digits=3):
    return f"{value:.{digits}f}" if value is not None else "—"


def feature_report(root, work, rows, groups, track_receipt):
    lines = [
        "# V4 實片節奏、站位與停頓",
        "",
        f"RTX 4090 經 NVDEC 解碼 {len(track_receipt['track_receipts'])} 部原片，"
        f"場景特徵覆蓋 {track_receipt['windows']} 個時間窗。"
        "表中沿用兩部保留影片的 18 段人工盲評。",
        "",
        "節奏使用 2 至 4 kHz 聲峰中相隔 0.16 至 1.25 秒的相鄰峰，計算母體變異數。"
        "聲峰可能來自同一拍的落桌、鄰桌或背景聲。站位移動量使用近、遠場區的前景質心，"
        "以局部前景面積校正位移，再以五個位移區間計算 0 至 1 的正規化熵。"
        "前景質心可能跟著球員以外的動作移動，屬於站位代理。",
        "",
        "發球前停頓代理取目標窗內或其前 1.25 秒最長的低動能聲峰空隙，"
        "空隙後須有相鄰擊球聲峰且上限為 6 秒。欄位保留重新起動的原片時間，"
        "單憑這項訊號只能定位待回看的停頓。",
        "",
        "| 人評分組 | 間隔變異數中位數，秒² | 位移熵中位數 | 開球前停頓代理中位數，秒 |",
        "|---|---:|---:|---:|",
    ]
    for group, stats in groups.items():
        values = [f"{number(s['median'])}（{s['n']}/{s['n_expected']}）" for s in stats.values()]
        lines.append(f"| {SCENE_NAMES[group]} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "括號內為有足夠訊號的段數。18 段來自同一批影片、相鄰片段可能相關。"
            "數值分布重疊，分組差異只能用來理解特徵。",
            "",
            "| 原速短片 | 人評 | 間隔變異數（間隔數） | "
            "位移熵（位移數） | 停頓秒數 | 重啟原片秒數 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        score = f" {number(r['score'], 0)}" if r["score"] is not None else ""
        lines.append(
            f"| [{r['id']}]({r['file']}) | {SCENE_NAMES[r['scene_type']]}{score} | "
            f"{number(r['rhythm_variance_sec2'])}（{r['hit_pair_count']}） | "
            f"{number(r['displacement_entropy'])}（{r['observed_steps']}） | "
            f"{number(r['pause_proxy_seconds'], 2)} | {number(r['pause_restart_sec'], 2)} |"
        )
    write_text(root / SIGNALS, "\n".join(lines) + "\n")
    save(work / "human_feature_audit.json", {"groups": groups, "rows": rows})


def receipt_audit(root: Path, work: Path, locked: dict, observations: list[dict]) -> dict:
    cache = work / "openai"
    db = cache / reviews.JOURNAL
    cap = locked["cap_nusd"]
    summary = reviews.usage_summary(cache, batch=locked["batch"], cap=cap)
    with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        receipts = reviews._load_records(connection)
    completed = {r["client_request_id"]: r for r in receipts if r["status"] == "completed"}
    items = {r["chunk_id"]: r for r in locked["items"]}
    seen = set()
    for datum in observations:
        receipt = completed[datum["client_request_id"]]
        item = items[datum["chunk_id"]]
        frame = receipt["frame_proof"]
        key = datum["chunk_id"], datum["model_tier"]
        if (
            key in seen
            or datum != review.row(item, receipt)
            or receipt["endpoint"] != reviews.ENDPOINT
            or receipt["item_sha256"] != reviews._sha(item)
            or datum["source_sha256"] != frame["source_sha256"]
            or len(set(frame["frame_pts"])) != frame["actual_frames"]
        ):
            raise ValueError("Scene label, billing receipt or frame binding differs")
        stored = cache / frame["manifest"]
        if read(stored) != {k: v for k, v in frame.items() if k != "manifest"}:
            raise ValueError("Evidence frame manifest changed")
        for index, sha in enumerate(frame["sha256"], start=1):
            if digest(stored.with_name(f"{index:02d}.jpg")) != sha:
                raise ValueError("Original review frame no longer matches its hash")
        seen.add(key)
    if len(completed) != len(seen) or sum(r.get("cost_nusd", 0) for r in receipts) > cap:
        raise ValueError("The final scene receipt set is incomplete or exceeds the cap")
    if (
        summary["spend_upper_usd"] > summary["cap_usd"]
        or summary["peak_reserved_usd"] > summary["cap_usd"]
    ):
        raise ValueError("Budget reservation exceeded the hard cap")
    summary["planned_sol"] = len(items)
    summary["planned_astra"] = (
        len(read(work / "astra_plan.json")) if locked.get("astra", True) else 0
    )
    summary["verified_frame_manifests"] = len(seen)
    summary["dataset_sha256"] = digest(root / locked.get("dataset", review.DATASET))
    return summary


def combined_usage(initial: dict, extra: dict) -> dict:
    def nanos(value):
        return round(value * reviews.NANO)

    if nanos(initial["spend_upper_usd"]) + nanos(extra["cap_usd"]) != review.CAP:
        raise ValueError("Training support did not share the original budget cap")
    additive = (
        "spent_usd",
        "held_usd",
        "spend_upper_usd",
        "unknown_held_usd",
        "active_reserved_usd",
        "metering_uncertainty_usd",
        "unknown_count",
        "active_reserved_count",
        "verified_frame_manifests",
    )
    out = dict(initial)
    for key in additive:
        out[key] = initial[key] + extra[key]
    out["remaining_usd"] = (review.CAP - nanos(out["spend_upper_usd"])) / reviews.NANO
    out["peak_reserved_usd"] = max(
        initial["peak_reserved_usd"], initial["spend_upper_usd"] + extra["peak_reserved_usd"]
    )
    out["by_model"] = {
        model_id: {key: val + extra["by_model"][model_id][key] for key, val in use.items()}
        for model_id, use in initial["by_model"].items()
    }
    out["budget_stop"] |= extra["budget_stop"]
    out["meter_fault"] |= extra["meter_fault"]
    out["receipt_statuses"] = dict(
        Counter(initial["receipt_statuses"]) + Counter(extra["receipt_statuses"])
    )
    out["initial_round"] = initial
    out["training_support"] = extra
    if out["remaining_usd"] < 0 or nanos(out["peak_reserved_usd"]) > review.CAP:
        raise ValueError("Cumulative experiment exposure exceeds the hard cap")
    return out


def classification(expected: dict, predicts: dict) -> dict:
    scenes = {scene: {label: 0 for label in model.CLASSES} for scene in model.CLASSES}
    eligible = Counter()
    for key, label in expected.items():
        row = predicts[key]
        scenes[label][row["scene_type"]] += 1
        if row["match_admitted"]:
            eligible[label] += 1
    return {
        "n": len(expected),
        "counts": dict(Counter(expected.values())),
        "eligible": {k: eligible[k] for k in scenes},
        "confusion": scenes,
    }


def dcg_for_delivery(rank: list[str], labels: dict, k=10) -> float:
    ideal = sorted(labels.values(), reverse=True)[:k]

    def gain(values):
        return sum((2.0**v - 1) / np.log2(i + 2) for i, v in enumerate(values))

    return float(gain([labels[i] for i in rank[:k]]) / gain(ideal))


def evaluate_human(human, truth, predictions, v3_eligible) -> dict:
    classes = {r["chunk_id"]: r["scene_type"] for r in human}
    raw = {key: predictions[key]["v3_raw_score"] for key in truth}
    scores = {key: predictions[key]["highlight_score"] for key in truth}
    prior_rank = evaluate.ordered(raw, v3_eligible & set(truth))[:10]
    gate = {key for key in truth if predictions[key]["match_admitted"]}
    current_rank = evaluate.ordered(scores, gate)[:10]
    gate_raw = {
        key: value - min(raw.values()) + 0.1 if key in gate else 0 for key, value in raw.items()
    }
    match = {key: value for key, value in truth.items() if classes[key] == "match_play"}
    return {
        "v3_ranking": evaluate.ranking_metrics(raw, truth),
        "v4_ranking": evaluate.ranking_metrics(scores, truth),
        "v4_gate_v3_ranker": evaluate.ranking_metrics(gate_raw, truth),
        "match_only_v3": evaluate.ranking_metrics(raw, match),
        "match_only_v4": evaluate.ranking_metrics(scores, match),
        "scene": classification(classes, predictions),
        "top": {"v3": prior_rank, "v4": current_rank},
        "v3_top_groups": dict(Counter(classes[key] for key in prior_rank)),
        "v4_top_groups": dict(Counter(classes[key] for key in current_rank)),
        "v3_delivered_ndcg": dcg_for_delivery(prior_rank, truth),
        "v4_delivered_ndcg": dcg_for_delivery(current_rank, truth),
    }


def render(root: Path, work: Path, result: dict, human: list[dict], pred: dict) -> None:
    metric = result["human"]
    fit = result["training"]
    usage = result["usage"]
    calib = fit["calibration"]
    scene = metric["scene"]
    before, after = metric["v3_ranking"], metric["v4_ranking"]
    v3_group, v4_group = metric["v3_top_groups"], metric["v4_top_groups"]
    teacher = result["teacher_reference"]
    lines = [
        "# V4 場景過濾與比賽精華排序",
        "",
        f"18 段人工盲評的 NDCG@10 從 **{number(before['ndcg_at_10'])}** "
        f"到 **{number(after['ndcg_at_10'])}**。V3 前十收錄 {v3_group.get('drill', 0)} 段練球，"
        f"V4 收錄清單包含 {v4_group.get('drill', 0)} 段練球與 {v4_group.get('idle', 0)} 段空檔，"
        f"入選真比賽 {scene['eligible']['match_play']}/{scene['counts']['match_play']} 段。",
        "",
        "## 18 段人工盲評結果",
        "",
        "| 排序方法 | NDCG@10 | Kendall τ-b | 實際收錄 NDCG@10 |",
        "|---|---:|---:|---:|",
        f"| V3 原始排序與舊回合門檻 | {number(before['ndcg_at_10'])} | "
        f"{number(before['tau_b'])} | {number(metric['v3_delivered_ndcg'])} |",
        f"| V4 場景門檻，沿用 V3 分數 | {number(metric['v4_gate_v3_ranker']['ndcg_at_10'])} | "
        f"{number(metric['v4_gate_v3_ranker']['tau_b'])} | — |",
        f"| V4 場景門檻與比賽排序 | {number(after['ndcg_at_10'])} | "
        f"{number(after['tau_b'])} | {number(metric['v4_delivered_ndcg'])} |",
        "",
        "實際收錄欄只計入通過門檻的片段，未滿十段的名額以 0 計。標準排序欄沿用 V3 對 18 段"
        "共同排名、對同分取平均的算法。人工比賽相關性只計 6 段比賽的精彩度。",
        "",
        "| 人工場景 | 判為比賽 | 判為練球 | 判為空檔 | 通過比賽門檻 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, counts in scene["confusion"].items():
        cells = " | ".join(str(counts[k]) for k in model.CLASSES)
        lines.append(f"| {SCENE_NAMES[label]} | {cells} | {scene['eligible'][label]} |")
    previous = (
        ("first_fit", "三分類初版"),
        ("second_fit", "加入聲峰對照特徵與舊空檔樣本"),
        ("unfiltered_fit", "OpenAI 補標 35 段訓練對照"),
    )
    lines.extend(
        [
            "",
            "## 歷次修改的影響",
            "",
            "| 實驗 | NDCG@10 | 真比賽入選 | 練球誤收 | 空檔誤收 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    history = [
        (name, read(work / folder / REPORT.with_suffix(".json").name)["human"])
        for folder, name in previous
        if (work / folder / REPORT.with_suffix(".json").name).is_file()
    ]
    for name, evidence in [*history, ("加入擊球聲峰與規律節奏門檻", metric)]:
        take = evidence["scene"]["eligible"]
        lines.append(
            f"| {name} | {number(evidence['v4_ranking']['ndcg_at_10'])} | "
            f"{take['match_play']}/6 | {take['drill']} | {take['idle']} |"
        )
    lines.extend(
        [
            "",
            "## 逐段理由與原速預覽",
            "",
            "| 盲評片段 | 原片區間，秒 | 人評 | 最終場景與模型比賽機率 | 分數 | 選擇原因 |",
            "|---|---:|---|---|---:|---|",
        ]
    )
    for r in human:
        p = pred[r["chunk_id"]]
        label = SCENE_NAMES[r["scene_type"]]
        if r["score"] is not None:
            label += f" {r['score']:.0f}"
        span = f"{r['timestamps']['start']:.2f} 至 {r['timestamps']['end']:.2f}"
        guess = SCENE_NAMES[p["scene_type"]]
        reason = DECISIONS[p["decision"]]
        if p["decision"] == "persistent_periodic_exchange":
            reason += (
                f"（變異數 {number(r['rhythm_variance_sec2'])} 與 "
                f"{number(r['context_variance_sec2'])} 秒²）"
            )
        elif p["decision"] == "insufficient_acoustic_contrast":
            reason += f"（{r['peak_density']:.3f} 與 {r['context_density']:.3f} 次/秒）"
        lines.append(
            f"| [{r['id']}]({r['file']}) | {span} | {label} | "
            f"{guess} {p['scene_probabilities']['match_play']:.3f} | "
            f"{p['highlight_score']:.2f} | {reason} |"
        )
    lines.extend(["", "### 通過門檻的盲評片段", ""])
    by_chunk = {r["chunk_id"]: r for r in human}
    for key in metric["top"]["v4"]:
        r, p = by_chunk[key], pred[key]
        lines.append(
            f"- [{r['id']}]({r['file']})，V4 比賽分 {p['highlight_score']:.2f}，"
            f"人工分 {number(r['score'], 0)}，人工場景為{SCENE_NAMES[r['scene_type']]}。"
        )
    if not metric["top"]["v4"]:
        lines.append("本次校準後沒有盲評片段通過門檻。")
    drill_ids = "、".join(r["id"] for r in human if r["scene_type"] == "drill")
    reviewed_matches = sorted(
        (r for r in human if r["scene_type"] == "match_play"), key=lambda r: (-r["score"], r["id"])
    )
    guards = calib["scene_guards"]
    lines.extend(
        [
            "",
            "### 人工確認的練球組",
            "",
            f"{drill_ids}。A10 的人工精彩度仍保留為 8 分。",
            "",
            "### 依人工確認可收錄的比賽",
            "",
            "、".join(f"[{r['id']}]({r['file']})（{r['score']:.0f} 分）" for r in reviewed_matches)
            + "。這份清單沿用人評選擇，機器成績仍以未覆核的自動結果計算。",
            "",
            "## 訓練、用量與範圍",
            "",
            f"- 比賽分類需有明顯擊球聲訊號。聲峰密度低於 {guards['low_density']:.3f} 次/秒，"
            f"且高出片段前後的幅度小於 {guards['minimum_contrast']:.3f} 次/秒時，排入空檔。"
            f"在足夠擊球聲峰下，片段與前後變異數都小於 {guards['periodic_variance']:.4f} 秒²，"
            "排入練球。數值由訓練影片估計。",
            f"- {fit['training_device']} 訓練三分類，練球與空檔的比賽分數係數為 0。"
            f"訓練標籤分布為 {fit['training_scene_counts']}。比賽排序使用 "
            f"{fit['ranker']['training_match_windows']} 段訓練比賽及 "
            f"{fit['ranker']['training_review_pairs']} 組偏好順序。",
            f"- 場景門檻 {calib['chosen']['threshold']:.2f}，校準單位 `{calib['grouping']}`，"
            f"共 {calib['fold_count']} 折。CPU 以既有特徵跑整個級聯 p95 "
            f"{number(fit['cpu_inference_latency_ms']['p95_ms'], 4)} ms。原片解碼和特徵提取另計。",
            f"- API 選入高分與聲峰長相持各 50 段，完成 Sol "
            f"{result['primary_completed']}/{usage['planned_sol']} 段，Astra "
            f"{result['secondary_completed']}/{usage['planned_astra']} 段。"
            f"既有 V3 高置信空檔觀察為分類輔助，訓練和校準只使用五部訓練影片。",
            f"- 額外完成 {result['support_completed']} 段訓練對照，"
            "包含開場、規律對練和空檔疑似誤收。"
            f"補標分布為 {result['support_scene_counts']}，費用已併入本次 US$45 上限。",
            f"- OpenAI Responses API 計費 US${usage['spent_usd']:.4f}。保守計入待確認額度後"
            f"最多 US${usage['spend_upper_usd']:.4f}，本次上限 US${usage['cap_usd']:.2f}，"
            f"本次保守剩餘 US${usage['remaining_usd']:.4f}，未對帳請求 {usage['unknown_count']}。",
        ]
    )
    for key, usage_ in usage["by_model"].items():
        lines.append(
            f"- `{key}` {usage_['calls']} 次有用量回執，輸入 {usage_['input_tokens']:,}、"
            f"輸出 {usage_['output_tokens']:,} tokens，US${usage_['cost_usd']:.4f}。"
        )
    lines.extend(
        [
            "",
            f"另外以 {teacher['n']} 段保留影片的 API 場景標註檢查。各類命中數依序為 "
            f"{teacher['eligible']['match_play']}/{teacher['counts'].get('match_play', 0)} 比賽、"
            f"{teacher['eligible']['drill']}/{teacher['counts'].get('drill', 0)} 練球、"
            f"{teacher['eligible']['idle']}/{teacher['counts'].get('idle', 0)} 空檔通過門檻。"
            "這組偏向既有高分及長回合，教師標籤與人工盲評分開計算。",
            "",
            "18 段已知人工場景只用於這次回歸驗收，來自兩部影片。"
            "本輪參照誤收樣本提出特徵修正，因此結果屬於這批片段的探索性回歸。"
            "跨球場使用仍須以不同錄影驗證。",
            "",
            f"[逐段原片特徵]({root / SIGNALS})"
            f" · [計費與評估 JSON]({root / REPORT.with_suffix('.json')})"
            f" · [980 段決策 JSONL]({work / 'predictions.jsonl'})",
            "",
        ]
    )
    fold = calib["guarded_out_of_fold"]
    if fold is not None:
        lines.extend(
            [
                f"按錄製場次交叉驗證時，比賽保留 {fold['match_recall']:.1%}，"
                f"練球仍有 {fold['drill_leakage']:.1%} 被誤收。"
                f"這項比率只基於 {fit['training_scene_counts']['drill']} 段可用訓練練球，"
                "且練球型態集中。跨錄影的穩定度仍不足。",
                "",
            ]
        )
    write_text(root / REPORT, "\n".join(lines))


def run(root: Path, *, only_features=False):
    work, previous = root / features.WORK, root / features.PREVIOUS
    cohort = v3.load(root)
    signals = features.load(work, cohort)
    _, truth, audience = evaluate.read_human(previous, None)
    if len(truth) != 18 or audience["group_counts"] != {"match": 6, "practice": 9, "idle": 3}:
        raise ValueError("The locked 18 human scene decisions are missing")
    rows, stats = feature_draw(audience, signals)
    for r in rows:
        if cohort["membership"][r["source"]] != "val" or digest(Path(r["file"])) != r["sha256"]:
            raise ValueError("Blind-review original clip has changed")
    feature_report(root, work, rows, stats, read(work / "features_receipt.json"))
    if only_features:
        return
    training = read(work / "training_receipt.json")
    dataset = root / review.DATASET
    prediction_file = work / "predictions.jsonl"
    if (
        digest(dataset) != training["dataset_sha256"]
        or digest(Path(training["model"])) != training["model_sha256"]
        or digest(prediction_file) != training["predictions_sha256"]
        or digest(work / "train_examples.jsonl") != training["training_sha256"]
    ):
        raise ValueError("Scene training inputs or outputs changed")
    observations = v3.jsonl(dataset)
    usage = receipt_audit(root, work, read(work / "plan.json"), observations)
    extra = []
    if training["training_support_sha256"]:
        support_file = root / support.DATASET
        if digest(support_file) != training["training_support_sha256"]:
            raise ValueError("The V4 training support used to train this model changed")
        directory = work / support.DIRECTORY
        extra = v3.jsonl(support_file)
        usage = combined_usage(
            usage, receipt_audit(root, directory, read(directory / "plan.json"), extra)
        )
    predicted = v3.jsonl(prediction_file)
    predictions = {r["chunk_id"]: r for r in predicted}
    if len(predicted) != len(predictions) or predictions.keys() != cohort["items"].keys():
        raise ValueError("Predictions must cover each original window once")
    if any(
        (r["highlight_score"] == 0) == r["match_admitted"]
        or r["match_admitted"] != r["stage2_evaluated"]
        for r in predicted
    ):
        raise ValueError("The match-only score mask was not applied")
    examples = v3.jsonl(work / "train_examples.jsonl")
    if {r["chunk_id"] for r in examples} & set(truth) or any(
        cohort["membership"][r["video_id"]] != "train" for r in examples
    ):
        raise ValueError("Held-out examples were used for training")
    v3_eligible = {
        r["chunk_id"] for r in v3.jsonl(previous / "rally_predictions.jsonl") if r["is_rally"]
    }
    metrics = evaluate_human(rows, truth, predictions, v3_eligible)
    archived = read(root / "reports/model_benchmark_report.json")["benchmark"][
        "human_match_evaluation"
    ]
    if not np.isclose(metrics["v3_ranking"]["ndcg_at_10"], archived["ndcg_at_10"], atol=1e-8):
        raise ValueError("The original V3 human benchmark did not reproduce")
    teacher = {
        k: r["scene_type"] for k, r in train.consensus(observations).items() if r["split"] == "val"
    }
    live_counts = Counter(r["model_tier"] for r in observations)
    result = {
        "feature_groups": stats,
        "human": metrics,
        "usage": usage,
        "training": training,
        "teacher_reference": classification(teacher, predictions),
        "primary_completed": live_counts[review.SOL],
        "secondary_completed": live_counts[review.ASTRA],
        "support_completed": len(extra),
        "support_scene_counts": dict(Counter(r["scene_type"] for r in extra)),
        "api_labels_with_serve_observed": sum(r["serve_present"] for r in (*observations, *extra)),
        "api_labels_by_scene": dict(Counter(r["scene_type"] for r in (*observations, *extra))),
        "human_labels_sha256": audience["rating_sha256"],
    }
    save(root / REPORT.with_suffix(".json"), result)
    render(root, work, result, rows, predictions)
    print(
        json.dumps(
            {
                "human": metrics["v4_ranking"],
                "usage_usd": usage["spent_usd"],
                "files": len(cohort["sources"]),
            }
        ),
        flush=True,
    )


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root", type=Path, required=True)
    args.add_argument("--features-only", action="store_true")
    parsed = args.parse_args()
    os.umask(0o077)
    run(parsed.root.resolve(), only_features=parsed.features_only)


if __name__ == "__main__":
    main()
