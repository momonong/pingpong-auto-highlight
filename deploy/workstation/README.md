# 剪輯工作區的部署

網頁入口使用 `https://highlightcraft.momonong.me/`，Android 的 API 與私人更新保留 `https://momonong.me/pingpong/`。兩個主機名稱都須列入 Studio 的 `PINGPONG_ALLOWED_HOSTS`，讓下載授權能核對各自的登入。HP 的 Caddy 提供登入頁與 API 的反向代理，並直接供應簽署的 Android 更新檔。剪輯電腦執行 FastAPI、FFmpeg 和私人 Drive 歸檔。

在剪輯電腦將已審查的版本放入 `~/.local/share/highlightcraft-studio/releases/` 下的獨立目錄。依下節備妥權重並執行 `uv sync --locked --no-dev`，驗證後讓相對符號連結 `current` 指向該目錄。帳號、上傳、剪輯和收據保存在同層的 `workspace/`。首次啟動會建立帳號 `momonong`。初始密碼位於本機私人檔案 `workspace/.admin-password`，登入後可在「帳號安全」更換。

## Studio 1.11.1 挑球修訂紀錄

沿用 1.11.0 的停寫、備份和隔離還原檢查。啟動時新增 `cut_review_history`，不回填舊版草稿。核對升級前後草稿數相同、外鍵正常及匿名存取仍受限制。每次成功儲存都會在同一筆交易內記錄該片段的前後狀態，讀取方式見[挑球修訂](../../README.md#本機讀取挑球修訂)。不必更新手機、轉送或代理設定。

如需回退，確認已無進行中的工作並保留最新備份，再指回 1.11.0。舊版仍能讀取草稿，但不會記錄其間的修訂。保留新表，備份與還原檢查繼續使用能辨識新表的 1.11.1 工具。

## Studio 1.11.0 候選與剪點

先部署 Studio，再發布 Android 0.7.0。核對上傳、剪輯、匯入、歸檔和合輯均已閒置，停止寫入並完成備份與還原檢查。已暫停的續傳要先確認沒有寫入，保留 .part 檔，並核對備份、還原及啟動後的檔案長度與資料庫確認的位移一致。保留前一版 release。啟動會新增 `cut_reviews`、`uploads.review_first`、`drive_imports.review_first` 與 `jobs.cut_plan_json`。舊版客戶端仍可走原有流程。初次開啟舊片的候選清單只會讀取現有分析，原片與原精華都會保留。

驗證舊片候選數、未決定狀態、試播和未登入存取限制，再切換兩份手機更新清單。若需退回 1.10.0，先暫停新上傳與輸出，確認無待處理的手動剪輯，再還原舊清單和服務連結。保留新版資料表與欄位，舊版無法編輯這些草稿。備份與還原繼續用 1.11.0 工具。

## Studio 1.10.0 Garmin 好球標記

沿用原 API 前綴及登入保護。切換前確認沒有進行中的上傳、剪輯、匯入、歸檔或合輯工作，備份資料並保留前版。啟動會新增 `garmin_devices`、`garmin_markers` 與帳號變更時撤銷配對的觸發器。回復 1.9.0 時保留新資料表，舊服務會停止接收計圈。後續備份還原使用已辨識新資料表的 1.10.0 工具。以 [手錶配對與實測流程](../../garmin/README.md) 核對授權、計圈時間與原片結果。

## Studio 1.9.0 手機登入

先上線 Studio，再發布 Android 0.6.0。維持現有單一 Studio 處理程序。手機綁定要求和一次性驗證都存在記憶體，服務重啟後未完成的要求須重試。新安裝的瀏覽器確認期限為五分鐘，已登入的手機啟用及日常登入驗證期限為九十秒。網址片段只用來核對配對請求，登入仍須已有帳號的授權和裝置簽章。

資料庫啟動時新增 `phone_keys` 及 `sessions` 的手機欄位。密碼、帳號啟用狀態或角色變更會解除綁定。舊版 Android 繼續使用原登入與私人更新通道。回復舊版時先停用手機授權並撤銷手機工作階段，保留帳號與影片，避免舊版無法管理已核發的手機登入。

## 備妥 Studio 1.8.1 權重

在 release checkout 根目錄執行以下命令。指定既有本機姿態模型目錄與 ResNet18 檔案。腳本依清單驗證完整 SHA-256，並把權重放入套件目錄，供原始碼安裝、wheel 建置和 Docker 建置取用。

```sh
python3 scripts/stage_studio_models.py \
  --models-dir "$local_models_dir" \
  --resnet18 "$local_resnet18_file"
```

原始碼已包含固定的 V5.5 排序權重。`--models-dir` 需要 `keypointrcnn_resnet50_fpn_coco-fc266e95.pth`。同一目錄如有 V5.5 或 V5.1 排序權重，通過雜湊檢查後也可用於打包。ResNet18 權重檔為 `resnet18-f37072fd.pth`。[發行權重清單](../../src/pingpong_highlight/models/studio_manifest.json)

發布 wheel 時，以已有的 Python 建置依賴快取執行 `uv build --offline --wheel --out-dir "$wheel_dir"`。建置會再次驗證樹內的發行權重並拒絕缺失或不符的檔案。Docker 建置使用同一個檢查，從已備妥權重的 checkout 建置。

標準安裝包含 PyTorch、TorchVision、Pillow 和 PyAV。已鎖定的工作站來源仍使用 CUDA 13.0 wheel。切換前核對服務環境中的 TorchVision 偵測算子和 FFmpeg，GPU 路徑另核對 CUDA 與 NVDEC。用一部原片跑完整剪輯，再從該工作的 `analysis.json` 核對 V5.5 正式模型出處、逐候選分流與可播放的精華。

將本目錄兩個 unit 安裝到使用者的 systemd 設定，執行 daemon-reload 後啟用。應用只監聽 `127.0.0.1:18128`，SSH 使用管理端既有的 `hp-server` 別名，把 HP 的 `127.0.0.1:18127` 轉到這個端點。先從 HP loopback 核對健康端點和匿名存取限制，再啟用 [Caddy 路由](../hp/pingpong.caddy)。此路由會移除外部前綴，應用以 `PINGPONG_ROOT_PATH=/pingpong` 產生網址及 Cookie 路徑。

正式 Drive 歸檔使用一份專用的 rclone Google 登入。用這個連線建立並核對「HighlightCraft／原始影片」，將擁有者、帳號與資料夾設定放在權限 0600 的 `~/.config/highlightcraft-studio/drive.env`。啟用後以登入帳號核對 `/api/config`，並從一筆測試影片核對雲端檔案與剪輯成品。[Drive 歸檔契約](../../docs/drive-original-archive.md)

發布 Android 時，以 `android/package_release.py` 產生版本化 APK 與 `latest.json`。在 HP 的 `/srv/highlightcraft-mobile/` 先安裝並驗證 APK，已有相同版本號的檔案只能接受相同位元組。最後原子替換 `latest.json`。以正式 HTTPS 下載並比對 SHA-256。剪輯電腦離線時，HP 仍可供應手機更新。

切換工作區版本前先確認沒有進行中的上傳、剪輯或歸檔，並備份 SQLite 與相關資料。保留上個 release 和正式路由的快照。回復前先核對目前版本與資料格式，避免用舊程式操作不相容的新資料。

## 用 46 秒實拍驗收正式站

在剪輯工作站安裝本版 wheel。將已核對的實拍原片保存在私人目錄 `~/.local/share/highlightcraft-studio/acceptance/1.8.1/source-46s.mp4`。驗收工具會核對內建的完整 SHA-256，並從工作站的 `~/.config/highlightcraft-studio/drive.env` 讀取歸檔設定。在私人終端機執行以下命令，可在提示出現時輸入目前的工作區密碼。

```sh
~/.local/share/highlightcraft-studio/current/.venv/bin/highlightcraft-verify-production --studio-181-smoke --username "$studio_owner"
```

工具經正式 HTTPS 上傳原片並等待剪輯完成，核對 V5.5 權重與剪輯緩衝，解碼合輯，再按 Drive 檔案 ID 回讀原片、合輯與分析 JSON，比對位元組數、MD5、SHA-256 和私人權限。歸檔關係與每個步驟存於同一目錄的 `operation.json`。中斷後用原命令接續。結束碼 0 表示三檔驗證完成，1 為校驗失敗，2 為參數或授權不足，3 表示作業仍待確認。

## 發布一批私人的實驗回看

在剪輯工作站執行以下命令。四個參數分別指向這批報表目錄、同批完成收據、正式工作區資料目錄及既有擁有者帳號。發布程式會核對資料集與合輯收據，驗證每支實片的 SHA-256，複製選入的播放媒體，最後原子替換私人索引。可用相同參數重複發布。

```sh
python3 scripts/publish_experiment_review.py \
  --reports "$review_reports" --completion "$review_completion" \
  --workspace "$studio_workspace" --owner "$review_owner"
```

擁有者登入後，在剪輯工作區按「實驗回看」。索引及影片都需要該帳號的有效瀏覽器工作階段。首頁卡片只連到工作區，工作站在私有資料目錄保存已發布的預覽。
