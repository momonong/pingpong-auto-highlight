# HighlightCraft V4 場景過濾

V4 先判斷比賽、練球或空檔。只有通過比賽機率與聲峰證據門檻的片段會進入第二級精彩度排序，其他片段的比賽分為 0。模型依原片時間窗的 2 至 4 kHz 聲峰、近遠場區的前景位移、停頓訊號和既有 V3 特徵判斷。

## 在既有語料重現

在 V3 研究工作目錄使用現有 Python 環境。`--root` 指向保有原片、V3 特徵、封存切分和人工盲評的專案根目錄。

```bash
export TT_DISTILL_SOL_MODEL=gpt-6.2-sol
export TT_DISTILL_ASTRA_MODEL=gpt-6.2-astra
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m research.tt_scene_v4.features --root "$project_root"
.venv/bin/python -m research.tt_scene_v4.review plan --root "$project_root"
CUDA_LAUNCH_BLOCKING=1 .venv/bin/python -m research.tt_scene_v4.train --root "$project_root" --device cuda
.venv/bin/python -m research.tt_scene_v4.report --root "$project_root"
```

訓練需要已完成且經驗證的 `dataset/tt_scene_distill_v4.jsonl`。若要在同一批上補跑未派發的審查，以 `review run` 取代 `review plan`。這個操作會使用已核准的 Doppler OpenAI 金鑰呼叫 OpenAI Responses API。每次派發前會確認輸入用量並從 US$45 預算預留，使用同一計畫和帳本續跑時會沿用已完成的記錄，也會保留無法對帳的預留。

本次訓練另用了鎖定的 `dataset/tt_scene_distill_v4_training_support.jsonl`。對照標註只取訓練影片，補標帳本從同一批預算扣除已結算的支出。

## 驗收證據

- `reports/v4_scene_feature_analysis.md` 列出人評分組的三項特徵和每段原速片段。
- `reports/v4_scene_report.md` 列出人評排序、入選與排除理由，以及 API 計費。
- `data/experiments/tt-scene-v4-20261130/models/v4_ranker.npz` 是含場景頭、門檻和排序權重的檔案。`model.load` 和 `model.predict` 可用 NumPy 對既有特徵推論。
- `data/experiments/tt-scene-v4-20261130/predictions.jsonl` 包含每段場景機率、選擇原因及第二級是否執行。`train_examples.jsonl` 記錄訓練標籤來源。

`serve_present` 為 true 表示審查回應在目標窗引述了可回看的發球影格。False 也包含抽樣影格未能確認發球的情況。場景師標可能出現不確定觀察。研究程式依場景訊號、置信度和目標窗證據選出可訓練的標籤。
