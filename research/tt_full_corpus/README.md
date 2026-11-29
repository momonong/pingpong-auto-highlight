# 桌球全片蒸餾 V3 研究檢查點

V3 完成 7 支原片的候選與盲抽查、雙層教師複核、精華重剪及學生訓練資料切分。這個版本保存研究程式與聚合收據。學生模型尚待訓練、獨立驗證及產品整合。

## 階段收據

| 階段 | 聚合結果 |
| --- | --- |
| 精華 V1 | 287 筆候選標註。共 653 筆已計費的候選及邊界等請求，對應 US$27.8145525。這份歷史收據另有 US$0.43426 保留額。 |
| 召回修正 V2 | 660 筆標註，包含承接及新標註。V2 用量收據列 675 筆已完成請求，對應 US$19.1573835。 |
| 分群蒸餾前置 | 3 支原片、169 個獨立視窗、219 筆教師標註，用量收據為 US$6.641822。V3 按原片、影格、請求與原始回應證據驗證後復用其中 189 筆。 |
| 全片 V3 | 4 支新增原片加上 3 支歷史原片，合計約 186.45 分鐘。812 個候選與 168 個全片盲抽點，產出 7,840 張八幀輸入證據。最終 930 筆教師標註覆蓋 667 個獨立視窗，含 741 筆新付費標註與 189 筆復用。 |

V3 主批 US$23.0113495，擴充後累計 US$28.669799，保留額與待確認請求均為零，低於該批 US$70 上限。擴充凍結 77 個此前未送審的候選，保留主批資料的原始前綴與抽樣分母。6 群的 812 個候選在 DGX Spark 與 NumPy 上得到相同的 Euclidean silhouette `0.2251501980`。這項結果只衡量特徵空間的分群結構。最終重剪成品為 15 段、原速 161.886 秒。抽查有 5 段 V3 高分、10 段中分及 10 段異常樣本，另列 5 段通過驗證的 V2 高分參考。

學生資料依錄影場次切分，保留完整的一場作驗證。`train` 共 469 筆，涵蓋 5 支影片與 2 個場次。`val` 共 198 筆，涵蓋另 2 支影片與 1 個場次。教師判為對打且精彩分數至少 7.5 的視窗，訓練只有 3 筆，驗證只有 2 筆。標準化統計只由 `train` 計算，優先採用已核對的 Astra 標註。分群與抽樣設計使用整批來源，最終模型品質仍需用新的獨立場次檢查。產品的預設流程依音訊、畫面動作與規則產生候選和排序。舊研究有獨立的凍結特徵排序實驗，V3 目前的完成證據止於教師資料與切分。

### 原始產物 SHA-256

| 既有私有產物 | SHA-256 |
| --- | --- |
| `tt_highlights_v1.jsonl` | `1cdf3bae00a02c4722c999401f248c373b26ba0a23b968efe5064c2e8ee4e4d8` |
| `tt_highlights_v2.jsonl` | `d5a9dac61ada859df36faceb641470cc6d8d4adaa21e7b3b31af789d20be3e19` |
| `tt_clustering_distill_v1.jsonl` | `d4653d947a16c1336f18e5f31b2d72a573f513648f1a1150e8e74e87193db3aa` |
| V3 凍結計畫 `plan.json` | `848a230e5522ea485db472ebb5bedb5b0a22b3928758da7563c4662cf68f98e0` |
| V3 主批標註前綴 | `b8925a2f13793f68d9faa72aadc251cfafc252c4a3ab5aa966b85e4f34dfe03c` |
| V3 擴充清單 `priority_expansion.json` | `a8aad53732d5917b22ccefb36e79dd410da1dcff16b7f2a4e5a326a96835bf23` |
| V3 完整標註 `tt_distill_v1.jsonl` | `38c27b4e2ba60ab20af0e211aaecd70b2e1a2fecde1e1dec82d2ff00d287a59f` |
| `train.jsonl` | `1f2cd8dc2005af51486a92191f479424cfdda7ec56d6c8c1cc5a663bbd86fd7a` |
| `val.jsonl` | `97ab2b46dc8f9d6a22fcd0fa1a2a4dfa4a667498f4f9f151da37eb46f22f90c7` |

研究來源工作樹的 Git 起點為 `e24c688f1ef1f38661d931dbe62ee5710df6d8f6`。匯入前的 21 份 Python、提示與 unit 檔案以相對路徑排序，每行以 `<路徑> <內容 SHA-256>` 加換行串接後，得到集合 SHA-256 `a5abf080dd6e70ef5dd59b63a64f5772e672422c4125670d51f25678f1ab409e`。此提交將原本的環境專用設定移至私有設定檔。

## 離線驗證

在 repository 根目錄執行。Python、NumPy、requests 和 pytest 由現有套件鎖定，研究用 OpenCV 安裝於同一個開發環境。若再次同步環境，重新執行第二行以安裝研究用依賴。

```sh
uv sync --locked --extra dev --no-group train
uv pip install --no-deps -r research/tt_full_corpus/requirements.txt
uv run --no-sync python -m pytest research/tt_full_corpus/tests
uv run --no-sync python -m research.tt_full_corpus.run --help
```

測試使用合成紀錄及替身網路回應，可在沒有原片、Drive、OpenAI 或 DGX Spark 的 checkout 執行。涵蓋完整 cohort 入場、原片／預覽證據驗證、原收據復用、已保留的未決請求跨重啟保留，以及同一批抽樣後追加選定視窗。

## 私有執行環境

- 原片、逐筆標註、SQLite 用量 journal、影格、剪輯與產物都在私有工作區維護。預設沿用 `data/experiments/tt-full-corpus-v3`、`data/experiments/tt-clustering-distill-v1`、`dataset/` 與 `reports/`。V1 與 V2 的歷史重跑入口分屬各自研究。本版保留 V3 所呼叫的媒體、分群、標註與收據相容元件。
- 上一個分群批次的 `monitor_config.json` 含 `remote`、`folder`、`input_dirs` 和選填 `sync_from`。依 [設定範例](monitor_config.json.example) 填入已授權的 Drive 及本機目錄。若單獨執行舊版特徵池工具，`TT_DISTILL_PINNED_MANIFEST` 指向既有私有清單，其 JSON 結構為原片 stem 對應 `[byte_size, md5]`。
- 續跑保留資料路徑、`cohort.json`、凍結 `plan.json`、`review_batch.json`、`review_ledger.sqlite3` 及原始標註。`TT_DISTILL_SOL_MODEL`、`TT_DISTILL_ASTRA_MODEL` 必須與原研究 binding 的教師鍵相同。CUDA 驗證時 `TT_DISTILL_SPARK_HOST` 需使用收據原有的 SSH 目標並沿用既有主機驗證。`TT_DISTILL_OPENAI_KEY_FILE` 指向研究專用的私有金鑰檔，僅在送出新請求前讀取。遇到未確認的付費請求，保留原 journal 與保留額，沿原請求核對。
- 有資源與資料授權的執行端需 FFmpeg、FFprobe、rclone，以及具備 NVDEC 的擷取環境與已授權的 DGX Spark 檢查環境。`freeze --count N` 一次凍結已確認批次，`check` 核對本機 cohort 就緒情形，`once` 或 `watch` 可進入付費複核，`prepare-priority` 凍結一次合規擴充。已有完成收據時沿用原階段與擴充雜湊。
- systemd user unit 僅供操作員依授權安裝。從 [執行環境範例](runtime.env.example) 製作 `%h/.config/tt-distill/runtime.env`，填入 repository、Python 執行檔及私有設定。
