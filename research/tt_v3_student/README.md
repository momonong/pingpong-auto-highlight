# HighlightCraft V3-Rally 與 V3-Ranker

本實驗使用前輪封存的七部原片和 469/198 場次切分。兩個 NPZ 權重都可用 NumPy 載入。有效對打使用正樣本加權 BCE。排序器使用三組可追溯的比較對及 Margin Ranking Loss。跨模型基準報表使用同一批 198 段與已驗證的 OpenAI 收據。

## 在剪輯工作站執行

在此隔離工作樹執行。以下 `research_root` 指向保存原始影片、封存、既有標註和 `reports/` 的專案目錄。`student_run` 是本輪持久的私有工作目錄。只為同一個本輪使用同一個工作目錄。

```bash
uv sync --locked --extra dev --group train
uv pip install -r research/tt_full_corpus/requirements.txt
export TT_DISTILL_SOL_MODEL=gpt-6.2-sol TT_DISTILL_ASTRA_MODEL=gpt-6.2-astra
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

uv run --no-sync python -m research.tt_v3_student.features --root "$research_root" --work "$student_run"
uv run --no-sync python -m research.tt_v3_student.train --root "$research_root" --work "$student_run"
uv run --no-sync python -m research.tt_v3_student.clips --root "$research_root" --work "$student_run"

uv run --no-sync python -m research.tt_v3_student.campaign plan --root "$research_root" --work "$student_run"
uv run --no-sync python -m research.tt_v3_student.campaign run --root "$research_root" --work "$student_run"
uv run --no-sync python -m research.tt_v3_student.rewatch --root "$research_root" --work "$student_run"
uv run --no-sync python -m research.tt_v3_student.trajectory --root "$research_root" --work "$student_run"
uv run --no-sync python -m research.tt_v3_student.ranking --root "$research_root" --work "$student_run"
```

`campaign plan` 只鎖定本地選片。`campaign run` 使用既有 Doppler OpenAI 憑證呼叫第一方 API，預算上限 US$50。`rewatch` 在訓練集尚缺已具證據的困難失誤時，從原先凍結的困難樣本選出一部分，改用密集影格再判讀。`trajectory` 追加只限訓練原片的高速取幀複核，`--dry-run` 只匯出影格與收據。同一個 US$50 上限涵蓋三個階段，任何未確認的請求都持續保留原支出預留及收據。保留工作目錄才能續跑。

以下命令重建報表與雜湊。將 `--opening-credit` 填為本輪開始時的估計餘額。有人工評分時，用盲評包附的 CSV 格式放在工作目錄的 `human_ratings.csv`，也可透過 `--human-ratings` 指定。重建報表會使用已落盤權重與標註。

CSV 的精彩度分數範圍為 0 至 10，片型可記為 `match`、`practice` 或 `idle`。練球片段可保留給定的精彩度分數或留空。比賽收錄評估沿用比賽分數，練球與空檔的收錄權重為 0。人工分組與收錄指標使用保留集上的原模型輸出。

```bash
uv run --no-sync python -m research.tt_v3_student.benchmark --root "$research_root" --work "$student_run" --opening-credit "$credit_before"
```

主要權重位於工作目錄的 `models/v3_rally.npz` 與 `models/v3_ranker.npz`。其中 `v3_rally` 的 `threshold` 以同一份權重輸出的 sigmoid 分數為輸入。推論入口為 `research.tt_v3_student.model` 的 `weights`、`forward` 和 `sigmoid`。向量使用 `features.py` 定義的固定時序欄位及同一原片的聲音底噪標準化。未對新的拍攝場次驗證時，度量只代表既有保留日。

`reports/model_benchmark_report.md` 含完整四方比較。標註、原始影片路徑、抽檢短片和帳本均屬私有研究資料。
