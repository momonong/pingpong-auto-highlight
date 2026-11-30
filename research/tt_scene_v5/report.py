"""Produce a traceable V5 LOSO acceptance report and original clip comparisons."""

import argparse
import os
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

from pingpong_highlight import __version__
from pingpong_highlight.pipeline import scene_pose, scene_ranker
from pingpong_highlight.pipeline.media import export_clip
from research.tt_full_corpus import reviews
from research.tt_highlights_v1.common import digest, read, save, write_text
from research.tt_scene_v5 import corpus, review
from research.tt_v3_student import corpus as prior

REPORT = Path("reports/v5_cross_session_report.md")
ARTIFACTS = Path("reports/v5_cross_session_clips")
STARTING_ESTIMATE = 92.55


def audit_usage(root: Path, work: Path) -> dict:
    api = work / "openai"
    locked = read(work / "review_plan.json")
    items = {x["chunk_id"]: x for x in locked["items"]}
    usage = reviews.usage_summary(
        api, batch=review.BATCH, cap=review.CAP, models=(review.SOL, review.ASTRA)
    )
    database = api / reviews.JOURNAL
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        receipts = reviews._load_records(con)
    exact = {r["client_request_id"]: r for r in receipts if r["status"] == "completed"}
    rows = prior.jsonl(root / corpus.DATASET)
    total_frames = 0
    duplicates = set()
    for row in rows:
        key = row["chunk_id"], row["model_tier"]
        item = items[key[0]]
        receipt = exact[row["client_request_id"]]
        proof = receipt["frame_proof"]
        if (
            key in duplicates
            or row != review.row(item, receipt)
            or receipt["endpoint"] != reviews.ENDPOINT
        ):
            raise ValueError("V5 dataset projection does not match its completed API ledger")
        duplicates.add(key)
        manifest = api / proof["manifest"]
        if read(manifest) != {k: v for k, v in proof.items() if k != "manifest"}:
            raise ValueError("V5 original frame evidence changed")
        for i, sha in enumerate(proof["sha256"], start=1):
            if digest(manifest.with_name(f"{i:02d}.jpg")) != sha:
                raise ValueError("V5 original evidence image changed")
            total_frames += 1
    if len(exact) != len(rows) or usage["peak_reserved_usd"] > 75 or usage["spend_upper_usd"] > 75:
        raise ValueError("The API audit cannot establish the requested hard budget")
    by_model = Counter(r["model_tier"] for r in rows)
    counts = {name: group["calls"] for name, group in usage["by_model"].items() if group["calls"]}
    if counts != by_model:
        raise ValueError("The API usage report does not reconcile per model")
    return usage | {
        "verified_observations": len(rows),
        "verified_images": total_frames,
        "by_target": dict(Counter(r["selection_reason"] for r in rows)),
        "completed_models": dict(by_model),
        "confirmed_scenes": dict(Counter(r["scene_type"] for r in rows)),
        "dataset_sha256": digest(root / corpus.DATASET),
    }


def ratio(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "無樣本"


def fraction(count, n):
    return f"{count}/{n}（{ratio(count / n)}）" if n else "無樣本"


def export(root: Path, source: dict, row: dict, label: str, count: int) -> dict:
    origin = prior.original(source)
    path = root / ARTIFACTS / f"{label}-{count:02}.mp4"
    sidecar = path.with_suffix(".json")
    start, end = (row["timestamps"][k] for k in ("start", "end"))
    proof = {
        "chunk_id": row["chunk_id"],
        "source_sha256": source["sha256"],
        "start": start,
        "end": end,
    }
    if not (
        path.is_file() and sidecar.is_file() and read(sidecar) == (proof | {"sha256": digest(path)})
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}")
        export_clip(origin, temporary, start, end)
        temporary.replace(path)
        save(sidecar, dict(proof, sha256=digest(path)))
    return dict(proof, path=str(path), sha256=digest(path))


def comparisons(root, work, manifest, predictions, *, make_clips):
    history = read(work / "v4_exact_replay.json")
    windows = read(work / "candidate_windows.json")
    image = {r["chunk_id"]: r for r in predictions}
    covered = [
        image[k]
        for k in history["misses"]
        if k in image and image[k]["v5"]["admitted"] and image[k]["scene_type"] == "match_play"
    ]
    covered.sort(key=lambda r: (-r["v5"]["score"], r["chunk_id"]))
    kept = []
    for label, candidates in (
        ("recovered-match", covered[:5]),
        ("prior-drill", [image.get(k, windows[k]) for k in history["drills"]]),
    ):
        for i, row in enumerate(candidates, start=1):
            source = manifest["sources"][row["video_id"]]
            evidence = export(root, source, row, label, i) if make_clips else None
            kept.append(row | {"case": label, "clip": evidence, "filename": source["filename"]})
    return kept, len(covered)


def run(root: Path, *, make_clips=True, source_commit=None) -> dict:
    work = root / corpus.WORK
    cohort = corpus.source_manifest(root)
    fit = read(work / "evaluation_receipt.json")
    inputs = read(work / "feature_receipt.json")
    old = read(work / "v4_exact_replay.json")
    selected = read(work / "review_plan.json")
    for path, sha in (
        (work / "loso_predictions.jsonl", fit["predictions_sha256"]),
        (Path(fit["checkpoint"]), fit["checkpoint_sha256"]),
        (work / "geometry.json", inputs["geometry_sha256"]),
        (work / "source_manifest.json", inputs["source_manifest_sha256"]),
        (work / "v5_studio_pose_features.npz", fit["studio_feature_receipt"]["pose_sha256"]),
    ):
        if digest(path) != sha:
            raise ValueError(f"V5 acceptance artifact changed: {path.name}")
    for source, sha in fit["studio_feature_receipt"]["cadence_sha256"].items():
        if digest(work / "cadence" / (source + ".npz")) != sha:
            raise ValueError(f"V5 cadence features changed: {source}")
    checkpoint = Path(fit["checkpoint"])
    weights = scene_ranker.load(checkpoint, require_acceptance=fit["acceptance"])
    if fit["acceptance"]:
        if checkpoint != root / corpus.WEIGHTS:
            raise ValueError("V5 passed without exporting the requested Studio weight path")
        if digest(weights["pose_weights"]) != scene_pose.WEIGHT_SHA256:
            raise ValueError("The accepted Studio pose model differs from its source")
    if len(fit["folds"]) != 5 or any(
        session in fold["train_sessions"] for session, fold in fit["folds"].items()
    ):
        raise ValueError("V5 acceptance receipt does not establish five disjoint folds")
    usage = audit_usage(root, work)
    studio_proof = work / "studio_original_smoke.json"
    wheel = work / "packages" / f"pingpong_auto_highlight-{__version__}-py3-none-any.whl"
    studio = read(studio_proof) if studio_proof.is_file() else None
    if studio and (
        not fit["acceptance"]
        or studio["weights_sha256"] != fit["checkpoint_sha256"]
        or not wheel.is_file()
        or studio["wheel_sha256"] != digest(wheel)
        or studio["algorithm_version"] != "point-reel-v5-scene-cascade"
        or studio["reel_seconds"] <= 0
    ):
        studio = None
    rows = prior.jsonl(work / "loso_predictions.jsonl")
    cases, recovered = comparisons(root, work, cohort, rows, make_clips=make_clips)
    excluded = sum(
        r.get("v5", {}).get("admitted") is False for r in cases if r["case"] == "prior-drill"
    )
    latest = fit["aggregate"]["v5"]["scene"]
    drills = latest["warm_up_drill"]
    if (
        recovered != len(fit["original_cases"]["rescued_matches"])
        or excluded != len(fit["original_cases"]["excluded_drills"])
        or fit["acceptance"] != (fit["acceptance_rates"] and fit["original_cases"]["targets_met"])
    ):
        raise ValueError("V5 original-case results disagree with the acceptance receipt")
    lines = [
        "# V5 跨場次驗收",
        "",
        f"以 {len(cohort['sources'])} 部原片、五個錄製日期做完整 LOSO。結果為"
        f" **{'通過' if fit['acceptance'] else '未通過'}**。"
        f"V5 保留 {fraction(latest['match_play']['accepted'], latest['match_play']['n'])} 比賽，"
        f"誤收 {fraction(drills['accepted'], drills['n'])} 練球。",
        "正式驗收要求比賽保留至少 75%、練球誤收至多 20%，並救回至少五段原漏抓比賽、"
        "排除四段原誤收練球。",
        "",
        "## 同批五折比較",
        "",
        "| 模型 | 比賽保留 | 練球排除 | 空檔誤收 | 場次平均 NDCG@10 |",
        "|---|---:|---:|---:|---:|",
    ]
    for version, data in fit["aggregate"].items():
        p, d, i = (data["scene"][k] for k in ("match_play", "warm_up_drill", "idle"))
        lines.append(
            f"| {version.upper()} | {fraction(p['accepted'], p['n'])} | "
            f"{fraction(d['n'] - d['accepted'], d['n'])} | {fraction(i['accepted'], i['n'])} | "
            f"{data['ndcg_fold_macro']:.3f} |"
        )
    lines.extend(
        [
            "",
            "V3 與 V4 使用各折訓練側重建，和 V5 共用參考片段及錄製日期。"
            "每折的模型與門檻只用其他日期的標籤校準。V3 的舊回合頭將練球視為對打。"
            "NDCG 以主桌比賽精彩度為相關性，練球及空檔的相關性為 0。",
            "本次參考集刻意增加高風險樣本，數值對應這批難例的表現。",
            "",
            "| 保留日期 | V3 比賽保留 / 練球誤收 | V4 比賽保留 / 練球誤收 |"
            " V5 比賽保留 / 練球誤收 |",
            "|---|---|---|---|",
        ]
    )
    for day, f in fit["folds"].items():
        rates = []
        for version in ("v3", "v4", "v5"):
            p, d = (f[version]["scene"][k] for k in ("match_play", "warm_up_drill"))
            rates.append(f"{p['accepted']}/{p['n']} · {d['accepted']}/{d['n']}")
        lines.append(f"| {day.removeprefix('capture-day-')} | " + " | ".join(rates) + " |")
    human = [r for r in rows if r["provenance"] == "human_original_blind"]
    support = Counter(r["session_id"] for r in rows if r["scene_type"] == "warm_up_drill")
    lines.extend(
        [
            "",
            f"參考集有 {len(human)} 段原始人工盲評，其餘採原片 API 標註。"
            f"{drills['n']} 段練球來自 {len(support)} 個日期。"
            "其他日期的練球率無法由這批樣本估計。",
            "",
            "## 場次差異及修正",
            "",
            f"V4 原始 {old['folds']} 折重播找到 {len(old['misses'])} 段漏抓的比賽和 "
            f"{len(old['drills'])} 段誤收的練球。七部原片覆蓋三個日期，另加入 Studio "
            "1 月 26 日一部與 4 月 25 日兩部。每個日期內的所有影片共同留出。",
            "",
            "| 日期 | 場區 2 至 4 kHz 訊號第 90 百分位 dBFS | 2 至 4 kHz 背景 dBFS | 桌面占畫面 |",
            "|---|---:|---:|---:|",
        ]
    )
    for day, videos in cohort["sessions"].items():
        data = [inputs["source_stats"][video] for video in videos]
        med = [
            float(np.median([r[k] for r in data]))
            for k in ("recorded_p90_dbfs", "noise_floor_dbfs", "table_fraction")
        ]
        lines.append(
            f"| {day.removeprefix('capture-day-')} | {med[0]:.1f} | {med[1]:.1f} | {med[2]:.2%} |"
        )
    signals = read(work / "window_signals.json")
    lines.extend(
        [
            "",
            "| V4 原例 | 段數 | V5 聲峰密度中位數 | 周邊聲峰密度中位數 | 對攻訊號中位數 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for title, keys in (("漏掉的比賽", old["misses"]), ("誤收的練球", old["drills"])):
        med = [
            float(np.median([signals[k][metric] for k in keys]))
            for metric in ("peak_density", "context_density", "opposition")
        ]
        lines.append(f"| {title} | {len(keys)} | {med[0]:.2f} | {med[1]:.2f} | {med[2]:.2f} |")
    lines.extend(
        [
            "",
            "麥克風硬體增益設定未記錄。錄到的電平同時受增益、距離及場內音源影響。"
            "V5 比較動態底噪、"
            "場次內區域標準化能量和前後合計最長 84 秒的節奏基線。"
            "以桌面四角將光流與前景位移換算為相對桌寬及桌長的單位。",
            "校正值已對應到這批原片。新角度需要可確認的桌面四角。",
            "",
            "## 從誤判到修改",
            "",
            "兩邊都有擊球和移動，足以讓初版 V5 把連續定點對練判成比賽。"
            "加入主桌球員的髖部位移、站姿和手臂相對軀幹的變化，"
            "再用 2 至 4 kHz 頻帶的頻譜通量保留規律擊球線索。"
            "節奏分類強烈指向練球，或連續擊球過於規律時，該片段在第一級被擋下。"
            "通過第一級的片段由比賽配對排序，排序權重依每折的訓練場次校準。",
        ]
    )
    earlier = work / "pose_free_fit" / "evaluation_receipt.json"
    if earlier.is_file():
        stages = read(earlier)["aggregate"]["v5"]["scene"]
        old_drill = stages["warm_up_drill"]
        alone = work / "v5_pose_recurrence_probe.json"
        lines += [
            "",
            f"加入姿態前誤收 {fraction(old_drill['accepted'], old_drill['n'])} 段練球。",
        ]
        if alone.is_file():
            attempt = read(alone)["('v5_pose', 0)"]
            p = attempt["result"]["match_play"]
            d = attempt["result"]["warm_up_drill"]
            lines.append(
                f"單獨加入姿態的探索組保留 {fraction(*p)} 比賽，誤收 "
                f"{fraction(*d)} 練球，排除原誤收的 {attempt['old_drills_excluded']}/4 段。"
                "探索和正式五折沿用同一批參考集。"
            )
    lines.extend(
        [
            "",
            f"## 片段對照 · 救回 {recovered} 段比賽 · 原誤收練球排除 {excluded}/4",
            "",
            "| 案例 | 原片時間 | V4 原結果 | V5 | 畫面可回看證據 |",
            "|---|---|---|---|---|",
        ]
    )
    for row in cases:
        original = "漏抓比賽" if row["case"] == "recovered-match" else "收錄練球"
        v5 = row.get("v5")
        result = "未在參考答案中" if v5 is None else ("保留" if v5["admitted"] else "排除")
        if v5 and v5.get("cadence_filtered"):
            result = "排除（節奏）"
        visible = str(row.get("observation") or "原片時間窗").replace("|", "/").replace("\n", " ")
        span = f"{row['timestamps']['start']:.2f} 至 {row['timestamps']['end']:.2f} 秒"
        source = f"[{row['filename']}]({row['clip']['path']})" if row["clip"] else row["filename"]
        lines.append(f"| {source} | {span} | {original} | {result} | {visible} |")
    lines.extend(
        [
            "",
            "## API 結算與版本",
            "",
            f"- 定向採樣 {len(selected['items'])} 段。"
            "Sol 與 Astra 檢查漏網比賽，Astra 審查疑似練球。"
            f"驗證 {usage['verified_observations']} 筆回應和 "
            f"{usage['verified_images']} 張 PTS 可追溯影格。",
            f"- OpenAI Responses API 實付 US${usage['spent_usd']:.4f}，"
            f"最高已預留 US${usage['peak_reserved_usd']:.4f}，"
            f"本輪 US$75.00 上限剩 US${usage['remaining_usd']:.4f}。"
            f"依開場估計 US${STARTING_ESTIMATE:.2f} 推算，"
            f"可用額度餘 US${STARTING_ESTIMATE - usage['spent_usd']:.2f}。",
            f"- 訓練裝置為 {fit['training_device']}。"
            f"第二級用了 {fit['training_pairs']} 組比賽配對做間隔排序。",
            "- Studio 輸入採與五折驗收同一套姿態、節奏與光流擷取程式。",
            f"- Git Commit `{source_commit}`。" if source_commit else "- 本輪 Git Commit 待記錄。",
            f"- [{'正式權重' if fit['acceptance'] else '實驗權重'}]({fit['checkpoint']})"
            f" · [定向標註 JSONL]({root / corpus.DATASET})"
            f" · [逐折預測 JSONL]({work / 'loso_predictions.jsonl'})",
            "",
        ]
    )
    for provider, model in usage["by_model"].items():
        lines.append(
            f"- {provider} 完成 {model['calls']} 次計量，輸入 {model['input_tokens']:,}、"
            f"輸出 {model['output_tokens']:,} tokens，US${model['cost_usd']:.4f}。"
        )
    if studio:
        lines.extend(
            [
                "",
                "## Studio 實片驗證",
                "",
                f"安裝 Studio {studio['version']} wheel 後，以 "
                f"`{studio['source_name']}` 從原片跑完候選、V5 篩選、排序和剪輯。"
                f"{studio['candidates']} 個候選中有 "
                f"{studio['decision_counts']['scene-filtered']} 個被場景級過濾，"
                f"採用 {studio['points']} 段並完成 {studio['reel_seconds']:.2f} 秒合輯。",
                f"[本機安裝套件]({wheel}) · [Studio 驗證紀錄]({studio_proof})",
            ]
        )
    detail = dict(
        fit,
        usage=usage,
        rescued_matches=recovered,
        excluded_original_drills=excluded,
        cases=cases,
        commit=source_commit,
        studio_smoke=studio,
    )
    save(root / REPORT.with_suffix(".json"), detail)
    write_text(root / REPORT, "\n".join(lines))
    return detail


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--commit")
    cli.add_argument("--no-clips", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    result = run(args.root.resolve(), make_clips=not args.no_clips, source_commit=args.commit)
    print(
        result["acceptance"],
        result["rescued_matches"],
        result["excluded_original_drills"],
        result["usage"]["spent_usd"],
    )


if __name__ == "__main__":
    main()
