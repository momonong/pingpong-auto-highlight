"""Write the V3 benchmark, real example cuts, and the metered delivery receipt."""

import argparse
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from research.tt_highlights_v1.common import digest, read, save, write_text
from research.tt_v3_student import evaluate
from research.tt_v3_student.campaign import AUGMENTED
from research.tt_v3_student.clips import choose_distinct, render
from research.tt_v3_student.corpus import ASTRA, SOL, jsonl, load
from research.tt_v3_student.features import FEATURE_VERSION
from research.tt_v3_student.ranking import canonical
from research.tt_v3_student.rewatch import (
    DENSE_DIR,
    TRAJECTORY_DIR,
    TRAJECTORY_STATUS,
    combined_labels,
    combined_usage,
    effective_status,
)

REPORT = Path("reports/model_benchmark_report.md")
REPORT_DATA = REPORT.with_suffix(".json")
CLIPS = Path("reports/model_benchmark_clips")
SPOT = Path("reports/model_benchmark_spot_checks.md")
USAGE = Path("reports/model_benchmark_usage.json")
HASHES = Path("reports/model_benchmark_sha256.json")
NAMES = {
    evaluate.HEURISTIC: "本地啟發式粗篩",
    evaluate.STUDENT: "本地 V3 學生模型",
    SOL: SOL,
    ASTRA: ASTRA,
}


def _label_index(corpus: dict, rows: list[dict]) -> dict:
    baseline = {r["chunk_id"]: r for r in corpus["base"] if r["model_tier"] == ASTRA}
    supplemental = {
        r["chunk_id"]: r
        for r in rows
        if r["model_tier"] == ASTRA
        and ("fault_evidence" not in r or r["fault_evidence"]["kind"] is not None)
    }
    return baseline | supplemental


def examples(corpus: dict, work: Path, new: list[dict], rally: dict, rank: dict) -> dict:
    teacher = _label_index(corpus, new)
    student_rank = evaluate.percentile(rank)
    train = corpus["membership"]
    pairs = [
        dict(
            corpus["items"][key],
            astra=label["highlight_score"],
            astra_rally=label["is_rally"],
            astra_reason=label["brief_reason"],
            astra_review_batch=label["review_batch"],
            local_percentile=student_rank[key],
            local_rally=rally[key]["is_rally"],
            local_rally_signal=rally[key]["probability"],
            local_rank_score=rank[key],
            evaluation_split=train[label["video_id"]],
        )
        for key, label in teacher.items()
    ]
    both = [
        r
        for r in pairs
        if r["astra"] >= 8
        and r["astra_rally"]
        and r["local_rally"]
        and r["local_percentile"] >= 0.85
    ]
    agreed = choose_distinct(
        sorted(
            both,
            key=lambda r: (
                r["evaluation_split"] != "val",
                -r["astra"],
                -r["local_percentile"],
                r["chunk_id"],
            ),
        ),
        5,
    )

    val_ids = {r["chunk_id"] for r in corpus["split"]["val"]}
    val_pairs = [r for r in pairs if r["chunk_id"] in val_ids]
    astra_pct = evaluate.percentile({r["chunk_id"]: r["astra"] for r in val_pairs})
    local_pct = evaluate.percentile({r["chunk_id"]: r["local_rank_score"] for r in val_pairs})
    for r in val_pairs:
        key = r["chunk_id"]
        r["percentile_difference"] = abs(astra_pct[key] - local_pct[key])
    disputed = choose_distinct(
        sorted(val_pairs, key=lambda r: (-r["percentile_difference"], r["chunk_id"])),
        5,
        tuple(agreed),
    )
    return {"consistent_high": agreed, "largest_disagreements": disputed}


def cut_examples(root: Path, corpus: dict, batches: dict) -> dict:
    prefix = {"consistent_high": "agreement", "largest_disagreements": "disagreement"}
    result = {}

    def one(case):
        filename, row = case
        path = root / CLIPS / filename
        prior = path.with_suffix(".json")
        if prior.is_file() and read(prior)["chunk_id"] != row["chunk_id"]:
            filename = f"trajectory/{path.stem}-{row['chunk_id'][:8]}.mp4"
            path = root / CLIPS / filename
        evidence = render(corpus["sources"][row["video_id"]], row, path)
        return {
            "clip": filename,
            "source": Path(corpus["sources"][row["video_id"]]["video_path"]).name,
            "timestamps": evidence["timestamps"],
            "sha256": evidence["sha256"],
            **{
                key: row[key]
                for key in (
                    "chunk_id",
                    "astra",
                    "astra_rally",
                    "astra_reason",
                    "astra_review_batch",
                    "local_percentile",
                    "local_rally",
                    "local_rally_signal",
                    "evaluation_split",
                )
            },
            "gap_in_validation_percentiles": row.get("percentile_difference"),
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        for group, rows in batches.items():
            queue = [(f"{prefix[group]}-{i:02d}.mp4", row) for i, row in enumerate(rows, 1)]
            result[group] = list(pool.map(one, queue))
    return result


def cut_fault_evidence(root: Path, corpus: dict, stage: dict) -> list:
    found = stage.get("trajectory_rechecks", {}).get("confirmed", [])
    result = []
    for index, row in enumerate(sorted(found, key=lambda item: item["chunk_id"]), 1):
        item = corpus["items"][row["chunk_id"]]
        source = corpus["sources"][item["video_id"]]
        first, last = row["evidence"]["source_seconds"]
        timestamps = {
            "start": max(item["timestamps"]["start"], first - 0.9),
            "end": min(item["timestamps"]["end"], last + 1.0),
        }
        filename = f"trajectory/fault-{index:02d}-{row['chunk_id'][:8]}.mp4"
        proof = render(source, dict(item, timestamps=timestamps), root / CLIPS / filename)
        result.append(
            dict(
                row,
                clip=filename,
                source=Path(source["video_path"]).name,
                render_seconds=proof["timestamps"],
                sha256=proof["sha256"],
            )
        )
    return result


def _score(value: float | None, fmt: str) -> str:
    return "待評" if value is None else format(value, fmt)


def _selection_yield(plan: dict, observations: list[dict]) -> dict:
    focus = {r["chunk_id"]: r for r in observations if r["astra_reason"] == "high_potential"}
    first = {r["chunk_id"]: r for r in observations if r["astra_reason"] == "hard_negative"}

    def count(result: dict, tags: set[str] | None = None) -> dict:
        considered = [row for key, row in result.items() if tags is None or key in tags]
        return {
            "reviewed": len(considered),
            "rally": sum(r["is_rally"] for r in considered),
            "at_least_8": sum(r["is_rally"] and r["highlight_score"] >= 8 for r in considered),
        }

    return {
        "high_all": count(focus),
        "audio": count(
            focus,
            {
                r["chunk_id"]
                for r in plan["high_potential"]
                if "at_least_6_consecutive_audio_peaks" in r["trigger"]
            },
        ),
        "bilateral": count(
            focus,
            {
                r["chunk_id"]
                for r in plan["high_potential"]
                if "top_10_percent_bilateral_flow" in r["trigger"]
            },
        ),
        "hard_sol": count(first),
    }


HUMAN_GROUP_NAMES = {"match": "比賽精華候選", "practice": "練球片段", "idle": "空檔"}


def _spot_text(clips: dict, reviewed: list[dict]) -> str:
    text = [
        "# V3 模型比對實片",
        "",
        "共同高分採 Astra 至少 8 分、V3-Rally 判為對打、V3-Ranker 位於全池前 15%。"
        "優先使用保留場次片段，訓練來源會在每筆標明。",
        "",
        "爭議五段以保留集內的 Astra 與 V3-Ranker 分數百分位差排序，同一球的重疊時間窗會去重。",
        "",
    ]
    if reviewed:
        text.extend(["## 人工盲評分組", "", "比賽精華候選清單收錄人工標為比賽的片段。", ""])
    for group, title in HUMAN_GROUP_NAMES.items():
        selected = [r for r in reviewed if r["group"] == group]
        if not selected:
            continue
        selected.sort(key=lambda row: (-(row["score"] or 0), row["id"]))
        text.extend([f"### {title}（{len(selected)} 段）", ""])
        for row in selected:
            start, end = (row["timestamps"][field] for field in ("start", "end"))
            score = f"{row['score']:g} 分。" if row["score"] is not None else ""
            note = row["note"].rstrip("。") + "。" if row["note"] else ""
            text.append(
                f"- {row['id']} · 原片 {start:.2f}-{end:.2f} 秒。{score}{note}"
                f" [播放](model_benchmark_clips/human_review/{row['id']}.mp4)"
            )
        text.append("")
    if reviewed:
        text.extend(["## 模型抽檢", ""])
    by_chunk = {r["chunk_id"]: r for r in reviewed}
    for group, label in (
        ("consistent_high", "兩者共同高分"),
        ("largest_disagreements", "排序差距最大"),
    ):
        group_clips = clips[group]
        level = "###" if reviewed else "##"
        text.extend([f"{level} {label}（{len(group_clips)}/5）", ""])
        for i, row in enumerate(group_clips, 1):
            when = row["timestamps"]
            score = row["astra"]
            percent = row["gap_in_validation_percentiles"]
            difference = f"。保留集百分位差 {percent:.0%}" if percent is not None else ""
            split = "保留集" if row["evaluation_split"] == "val" else "訓練場次"
            rationale = row["astra_reason"].strip().rstrip("。")
            decision = "對打" if row["local_rally"] else "排除"
            reviewed_clip = by_chunk.get(row["chunk_id"], {})
            group_name = HUMAN_GROUP_NAMES.get(reviewed_clip.get("group"))
            human_note = f"人工標為{group_name}（{reviewed_clip['id']}）。" if group_name else ""
            text.append(
                f"{i}. **{split}** · {row['source']} {when['start']:.2f}-{when['end']:.2f} 秒。"
                f"Astra {score:g} 分，{rationale}。V3-Rally {decision}，"
                f"V3-Ranker 全池百分位 {row['local_percentile']:.0%}{difference}。"
                f"{human_note}[播放](model_benchmark_clips/{row['clip']})"
            )
        text.append("")
    return "\n".join(text)


def _report_text(info: dict) -> str:
    e, usage, rally, rank = (info[i] for i in ("benchmark", "usage", "rally", "ranker"))
    augmentation = info["augmentation"]
    fixed = rally["validation"]
    ordinary = rally["validation_at_0_5"]
    a, human = e["Astra_ref_evaluation"], e["human_ref_evaluation"]
    match = e["human_match_evaluation"]
    by_model = e["rows"]
    comparable = e["n_common"]
    refs = e["original_ref_counts"]
    changes = e["rally_decision_changes_vs_heuristic"]
    clipped = info["spots"]
    raw = info["preprocessing"]
    plan_counts = info["plan_counts"]
    selection = info["selection_yield"]
    leads, audio, bilateral, hard_sol = (
        selection[name] for name in ("high_all", "audio", "bilateral", "hard_sol")
    )
    text = [
        "# HighlightCraft V3 模型基準",
        "",
        f"封存的 469 段訓練/198 段驗證使用拍攝日期分組。V3-Rally 在保留場次漏抓 "
        f"**{fixed['fn']}/{fixed['tp'] + fixed['fn']}（{fixed['miss_rate']:.2%}）**，"
        f"每段推論 p95 **{rally['latency']['p95_ms']:.4f} ms**。"
        f"1D 時序特徵的兩層 MLP 在 RTX 4090 訓練，由工作站 CPU 執行單段推論。",
        "",
        "## 對打辨識",
        "",
        "| 原標註與學生判定 | 預測對打 | 預測非對打 |",
        "|---|---:|---:|",
        f"| 原標註對打 | {fixed['tp']} | {fixed['fn']} |",
        f"| 原標註非對打 | {fixed['fp']} | {fixed['tn']} |",
        "",
        f"正樣本權重 {rally['positive_weight']}。"
        f"門檻 {rally['threshold']:.6f} 由兩個訓練日的場次外分數選出。"
        f"這個門檻保留 {fixed['keep_rate']:.1%} 的驗證視窗，"
        f"非對打排除率 {fixed['specificity']:.2%}。"
        f"以 0.5 診斷門檻則漏抓 {ordinary['fn']}/{ordinary['tp'] + ordinary['fn']}"
        f"（{ordinary['miss_rate']:.2%}）。"
        f"兩個原片的漏抓率分別為 "
        + "、".join(f"{row['miss_rate']:.2%}" for row in rally["validation_sources"].values())
        + "。",
        "",
        f"前處理以 4090 NVDEC 掃描 {raw['media_sec'] / 60:.2f} 分鐘，"
        "使用 2-4 kHz 聲峰與間隔變異、20 帶 Log-Mel、雙側動態曲線與 Farneback 光流。"
        f"7 部影片的光流與解碼工作累計 {raw['motion_sec']:.1f} 秒，"
        f"音訊特徵累計 {raw['audio_sec']:.1f} 秒。表中的本地延遲從已提取特徵開始。",
        "",
        "## 四方基準",
        "",
        f"對打召回以凍結標註的 {refs['rally']} 段對打與 {refs['non_rally']} 段非對打為參考。"
        f"其中 {refs['by_teacher'][ASTRA]} 個樣本的原標註採 Astra，"
        f"{refs['by_teacher'][SOL]} 個採 Sol，兩教師的召回可能因共用標註而偏高。"
        f"本地粗篩沿用凍結的候選通過規則，盲抽視窗按定點是否在候選範圍計入。",
        "",
        "| 模型 | 驗證段數 | 對打召回 | TP/FN/FP/TN | p50/p95 ms（量測數） | 平均 API USD/段 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key in evaluate.MODELS:
        row = by_model[key]
        latency = row["latency_ms"]
        text.append(
            f"| {NAMES[key]} | {row['n']} | {_score(row['recall'], '.2%')} | "
            f"{row['tp']}/{row['fn']}/{row['fp']}/{row['tn']} | "
            f"{_score(latency['p50_ms'], '.4g')}/{_score(latency['p95_ms'], '.4g')} "
            f"（{latency['n']}） | {_score(row['mean_usd_per_window'], '.5f')} |"
        )
    text.extend(
        [
            "",
            "API 延遲為原始請求到回應的實測時間，含網路。單段成本按原始用量收據計算，"
            "驗證集中沿用的已付費收據只計入比較表。這輪帳本只累計本次新呼叫。",
            f"兩教師對 {e['n_teacher_agreement']}/{comparable} 段的有效對打判定一致。",
            "",
            f"與粗篩相比，學生找回 {changes.get('rally_recovered', 0)} 段原先漏掉的對打，"
            f"另外漏掉 {changes.get('rally_new_miss', 0)} 段。"
            f"移除 {changes.get('negative_removed', 0)} 段粗篩誤收的非對打，"
            f"另誤收 {changes.get('negative_included', 0)} 段。",
            "",
            f"### Top 10 精彩球重合數（共同 {comparable} 段）",
            "",
            "每個模型先用自己的判定保留對打，再依自己的分數排序。遇到同分以固定片段 ID 排序。"
            "同一來源的重疊窗先去重，重合數按固定片段 ID 計算。"
            "百分位歧異以原始分數計算，同分使用平均名次。",
            "",
            "| 模型 | 粗篩 | V3 學生 | Sol | Astra |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key in evaluate.MODELS:
        vals = " | ".join(str(e["top10_overlap"][key][other]) for other in evaluate.MODELS)
        text.append(f"| {NAMES[key]} | {vals} |")
    text.extend(
        [
            "",
            "## 成對排序與標註擴充",
            "",
            f"目標選片 {plan_counts['high_potential']} 段高潛力及 "
            f"{plan_counts['hard_negative']} 段困難負例。"
            f"完整保留集比較需補 {plan_counts['reference_fill']} 筆教師結果。"
            f"共寫入 {augmentation['new_rows']} 筆新標註，"
            f"鎖定工作中完成 {augmentation['phase_completed']}/"
            f"{augmentation['phase_requested']} 個請求。",
            "",
            f"按每段代表標註計算，8 分以上對打由 {info['high_count_before']} 增至 "
            f"**{info['high_count_after']}**。其中訓練場次由 **{info['train_high_before']}** "
            f"增至 **{info['train_high_after']}**。"
            f"定向困難樣本中有 {augmentation['hard_negatives_validated']} 段被判為非對打，"
            f"{augmentation['hard_explicit_faults']} 段有明確失誤類型或標籤。"
            "聲峰連續性與雙側位移僅用來抽樣，拍數與出界以可回看的影格觀察記錄。",
            "",
            "| 定向抽樣 | 已審 | 對打 | 8 分以上 |",
            "|---|---:|---:|---:|",
            f"| 高潛力合計 | {leads['reviewed']} | {leads['rally']} | {leads['at_least_8']} |",
            f"| 連續聲峰至少 6 次 | {audio['reviewed']} | "
            f"{audio['rally']} | {audio['at_least_8']} |",
            f"| 雙側動態前 10% | {bilateral['reviewed']} | "
            f"{bilateral['rally']} | {bilateral['at_least_8']} |",
            f"| 困難候選的 Sol 第一輪 | {hard_sol['reviewed']} | "
            f"{hard_sol['rally']} | {hard_sol['at_least_8']} |",
            "",
            "同一高潛力片段可能同時符合兩個條件。",
            "",
            f"排序器用 Margin Ranking Loss（margin {rank['margin']:g}）微調 "
            f"{sum(rank['pair_counts'].values())} 對。"
            f"精彩相持對普通短球 {rank['pair_counts'].get('highlight_over_short', 0)} 對，"
            f"普通對打對熱鬧失誤 {rank['pair_counts'].get('rally_over_fault', 0)} 對，"
            f"熱鬧失誤對空檔 {rank['pair_counts'].get('fault_over_idle', 0)} 對。",
            "",
            "| 參考評分 | 段數 | V3-Ranker NDCG@10 | Kendall τ-b |",
            "|---|---:|---:|---:|",
            f"| Astra | {a['n']} | {_score(a['ndcg_at_10'], '.4f')} | "
            f"{_score(a['tau_b'], '.4f')} |",
            f"| 人工數字評分 | {human['n']}/{human['pack_size']} | "
            f"{_score(human['ndcg_at_10'], '.4f')} | {_score(human['tau_b'], '.4f')} |",
            f"| 人工比賽收錄準則 | {match['n']}/{human['pack_size']} | "
            f"{_score(match['ndcg_at_10'], '.4f')} | {_score(match['tau_b'], '.4f')} |",
            "",
            f"裁切了 {len(clipped['consistent_high'])} 段共同高分、"
            f"{len(clipped['largest_disagreements'])} 段排名歧異。"
            "[抽檢時間與短片](model_benchmark_spot_checks.md)。"
            "[匿名實片評分包](model_benchmark_clips/human_review/blind_review.mp4)"
            "與 [CSV 範本](model_benchmark_clips/human_review/ratings_template.csv)。",
            "",
            "## 本輪 OpenAI API 費用",
            "",
            f"本輪支出 **US${usage['spent_usd']:.6f}**，上限 US${usage['cap_usd']:.2f}。"
            f"保留額與計費不確定差額 US${usage['held_usd']:.6f}，"
            f"本輪尚可動用 US${usage['remaining_usd']:.2f}。"
            f"依使用者提供的約 US${usage['user_reported_opening_credit_usd']:.2f} 扣除本輪支出，"
            f"推算可用額度約 **US${usage['estimated_credit_left_usd']:.2f}**。",
            "",
            "| 模型 | 已計費請求數 | 輸入 Tokens | 輸出 Tokens | 支出 USD |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for tier, row in usage["by_model"].items():
        text.append(
            f"| {tier} | {row['calls']} | {row['input_tokens']} | {row['output_tokens']} | "
            f"{row['cost_usd']:.6f} |"
        )
    text.extend(
        [
            "",
            f"預算熔斷：{'有' if usage['budget_stop'] else '無'}。"
            f"仍未知的付費收據：{usage['unknown_count']}。"
            "以指定的 Doppler OpenAI API key 直連 Responses API，按 Standard 短上下文費率結算。"
            "[OpenAI API 定價](https://developers.openai.com/api/docs/pricing)",
            "",
            "[用量收據](model_benchmark_usage.json) · [產出 SHA-256](model_benchmark_sha256.json)",
            "",
        ]
    )
    pair_section = text.index("## 成對排序與標註擴充")
    if dense := augmentation.get("dense_rechecks"):
        text[pair_section + 2 : pair_section + 2] = [
            f"同一批困難候選有 {dense['completed']}/{dense['planned']} 段使用密集取幀複核，"
            f"其中 {dense['new_explicit_fault_windows']} 段有可回看核對的失誤標籤。",
            "",
        ]
    if trajectory := augmentation.get("trajectory_rechecks"):
        text[pair_section + 2 : pair_section + 2] = [
            f"針對已知疑似擊球與落點，以 1024 像素原片影格及較密的取樣時間複核 "
            f"{trajectory['completed']}/{trajectory['planned']} 段，"
            f"其中 {len(trajectory['confirmed'])} 段有可回看核對的失誤證據。",
            "",
            *[
                f"- {row['source']}，{row['evidence']['source_seconds'][0]:.3f} 至 "
                f"{row['evidence']['source_seconds'][1]:.3f} 秒，"
                f"{row['evidence']['observation']} "
                f"[播放實片](model_benchmark_clips/{row['clip']})"
                for row in info["fault_clips"]
            ],
            "",
        ]
    if previous := info.get("previous_ranker_eval"):
        text[pair_section + 2 : pair_section + 2] = [
            f"在相同的 {a['n']} 段保留集，暫行版與新版的 Astra NDCG@10 分別為 "
            f"{previous['ndcg_at_10']:.4f} 和 {a['ndcg_at_10']:.4f}，"
            f"Kendall τ-b 分別為 {previous['tau_b']:.4f} 和 {a['tau_b']:.4f}。",
            "",
        ]
    if not rank["target_preference_pairs_complete"]:
        sizes = rank["pair_counts"]
        text[pair_section + 2 : pair_section + 2] = [
            "有明確影格證據的失誤比較對仍有缺口，本次排序器為暫行版。"
            f"暫行訓練另用 {sizes.get('rally_over_active_decoy', 0)} 對「一般對打 > 高動態非對打」"
            f"以及 {sizes.get('active_decoy_over_idle', 0)} 對「高動態非對打 > 空檔」。",
            "",
        ]
    if match["n"]:
        groups = human["group_counts"]
        section = [
            "## 人工盲評與比賽收錄",
            "",
            f"{human['pack_size']} 段盲評中，人工標出 {groups.get('match', 0)} 段比賽、"
            f"{groups.get('practice', 0)} 段練球與 {groups.get('idle', 0)} 段空檔，"
            f"其中 {human['n']} 段有數字評分。"
            "人工數字評分採原始分數。比賽收錄準則沿用比賽分數，"
            "練球與空檔的收錄權重為 0。兩種指標均使用盲評前凍結的模型輸出。",
            "",
            "| 模型 | 人工數字 NDCG@10 | 人工數字 Kendall τ-b | "
            "比賽收錄 NDCG@10 | 比賽收錄 Kendall τ-b | 自動候選 Top 10 的練球數 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name in (evaluate.HEURISTIC, evaluate.STUDENT, SOL, ASTRA):
            row = by_model[name]
            score = row["ranking_vs_human"]
            reel = row["ranking_vs_human_match"]
            tags = row["human_blind_top10_groups"]
            section.append(
                f"| {NAMES[name]} | {_score(score['ndcg_at_10'], '.4f')} | "
                f"{_score(score['tau_b'], '.4f')} | {_score(reel['ndcg_at_10'], '.4f')} | "
                f"{_score(reel['tau_b'], '.4f')} | {tags.get('practice', 0)}/{sum(tags.values())} |"
            )
        section.extend(
            [
                "",
                "比賽收錄指標比較原始排序分數。練球數則統計模型自己的對打判定通過後，"
                "在盲評片段中選出的前十段。",
                "[人工分組與實片](model_benchmark_spot_checks.md)",
                "",
            ]
        )
        index = text.index("## 本輪 OpenAI API 費用")
        text[index:index] = section
    return "\n".join(text)


def deliver(root: Path, work: Path, *, opening_credit: float, human: Path | None = None) -> dict:
    corpus = load(root)
    rally_metrics = read(work / "rally_metrics.json")
    rank_metrics = read(work / "rank_metrics.json")
    if (
        digest(work / "rally_predictions.jsonl") != rally_metrics["predictions_sha256"]
        or digest(work / "rank_predictions.jsonl") != rank_metrics["predictions_sha256"]
        or digest(root / AUGMENTED) != rank_metrics["dataset_sha256"]
    ):
        raise ValueError("Training or prediction artifacts differ from their receipts")
    plan = read(work / "directed_plan.json")
    augmented = jsonl(root / AUGMENTED)
    new = combined_labels(work)
    rally = {r["chunk_id"]: r for r in jsonl(work / "rally_predictions.jsonl")}
    rank = {r["chunk_id"]: r["score"] for r in jsonl(work / "rank_predictions.jsonl")}
    results = evaluate.table(root, work, corpus, new, rally, rank, human)
    reviewed = results["human_ref_evaluation"]["clips"]
    reviewed_media = []
    for row in reviewed:
        path = root / CLIPS / "human_review" / (row["id"] + ".mp4")
        if digest(path) != row["sha256"]:
            raise ValueError("Reviewed video differs from the frozen blind pack")
        reviewed_media.append(path)
    clips = cut_examples(root, corpus, examples(corpus, work, new, rally, rank))
    write_text(root / SPOT, _spot_text(clips, reviewed))
    usage = combined_usage(work)
    usage.update(
        user_reported_opening_credit_usd=opening_credit,
        estimated_credit_left_usd=round(opening_credit - usage["spent_usd"], 6),
        estimated_credit_after_all_reservations_usd=round(
            opening_credit - usage["spend_upper_usd"], 6
        ),
    )
    save(root / USAGE, usage)
    stage = effective_status(work)
    fault_clips = cut_fault_evidence(root, corpus, stage)

    def high_counts(rows):
        return Counter(
            corpus["membership"][row["video_id"]]
            for row in canonical(rows).values()
            if row["is_rally"] and row["highlight_score"] >= 8
        )

    counts, updated = high_counts(corpus["base"]), high_counts(augmented)
    sources = [read(path) for path in (work / FEATURE_VERSION).glob("v_*.json")]
    info = {
        "benchmark": results,
        "usage": usage,
        "rally": rally_metrics,
        "ranker": rank_metrics,
        "plan_counts": {
            k: len(plan[k]) for k in ("high_potential", "hard_negative", "reference_fill")
        },
        "augmentation": stage,
        "selection_yield": _selection_yield(plan, new),
        "spots": clips,
        "fault_clips": fault_clips,
        "high_count_before": sum(counts.values()),
        "high_count_after": sum(updated.values()),
        "train_high_before": counts["train"],
        "train_high_after": updated["train"],
        "preprocessing": {
            "media_sec": sum(r["media_seconds"] for r in sources),
            "motion_sec": sum(r["motion_seconds"] for r in sources),
            "audio_sec": sum(r["audio_seconds"] for r in sources),
        },
    }
    archived = work / "before-trajectory/report.json"
    if archived.is_file():
        before = read(archived)["benchmark"]["Astra_ref_evaluation"]
        if before["n"] == results["Astra_ref_evaluation"]["n"]:
            info["previous_ranker_eval"] = before
    save(root / REPORT_DATA, info)
    write_text(root / REPORT, _report_text(info))
    files = (
        [root / path for path in (AUGMENTED, SPOT, REPORT, REPORT_DATA, USAGE)]
        + [
            work / path
            for path in (
                "models/v3_rally.npz",
                "models/v3_ranker.npz",
                "openai/review_ledger.sqlite3",
                "rally_predictions.jsonl",
                "rank_predictions.jsonl",
                "rank_pairs.jsonl",
                "rally_metrics.json",
                "rank_metrics.json",
                "directed_plan.json",
                "campaign_status.json",
                "human_blind_manifest.json",
                "window_features.npz",
                "window_metadata.json",
            )
        ]
        + [root / CLIPS / r["clip"] for batch in clips.values() for r in batch]
        + [root / CLIPS / r["clip"] for r in fault_clips]
        + reviewed_media
        + [
            root / CLIPS / "human_review/blind_review.mp4",
            root / CLIPS / "human_review/ratings_template.csv",
        ]
    )
    ratings = human or work / "human_ratings.csv"
    if ratings.is_file():
        files.append(ratings.resolve())
    if (work / "campaign_with_rewatch.json").is_file():
        files.extend(
            [
                work / "campaign_with_rewatch.json",
                work / DENSE_DIR / "review_ledger.sqlite3",
            ]
        )
    if (work / TRAJECTORY_STATUS).is_file():
        files.extend(
            [
                work / TRAJECTORY_STATUS,
                work / TRAJECTORY_DIR / "review_ledger.sqlite3",
                work / TRAJECTORY_DIR / "trajectory_plan.json",
                work / TRAJECTORY_DIR / "input_evidence.json",
            ]
        )
    save(
        root / HASHES,
        {str(p.relative_to(root)) if p.is_relative_to(root) else str(p): digest(p) for p in files},
    )
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--opening-credit", type=float, required=True)
    parser.add_argument("--human-ratings", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    info = deliver(
        args.root.resolve(),
        args.work.resolve(),
        opening_credit=args.opening_credit,
        human=args.human_ratings,
    )
    print(
        {
            "compared_windows": info["benchmark"]["n_common"],
            "astra_ref": info["benchmark"]["Astra_ref_evaluation"],
            "human_ref": {
                key: info["benchmark"]["human_ref_evaluation"][key]
                for key in ("status", "reviewed_count", "n", "ndcg_at_10", "tau_b")
            },
            "human_match": info["benchmark"]["human_match_evaluation"],
            "spots": {key: len(group) for key, group in info["spots"].items()},
            "used_usd": info["usage"]["spent_usd"],
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
