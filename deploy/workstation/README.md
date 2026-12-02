# 剪輯工作區的部署

正式入口使用 `https://momonong.me/pingpong/`。HP 的 Caddy 提供登入頁與 API 的反向代理，並直接供應簽署的 Android 更新檔。剪輯電腦執行 FastAPI、FFmpeg 和私人 Drive 歸檔。

在剪輯電腦將已審查的版本放入 `~/.local/share/highlightcraft-studio/releases/` 下的獨立目錄。依下節備妥權重並執行 `uv sync --locked --no-dev`，驗證後讓相對符號連結 `current` 指向該目錄。帳號、上傳、剪輯和收據保存在同層的 `workspace/`。首次啟動會建立帳號 `momonong`。初始密碼位於本機私人檔案 `workspace/.admin-password`，登入後可在「帳號安全」更換。

## 備妥 Studio 1.8.1 權重

在 release checkout 根目錄執行以下命令。指定既有本機權重目錄與 ResNet18 檔案。腳本依清單驗證完整 SHA-256，並把權重放入套件目錄，供原始碼安裝、wheel 建置和 Docker 建置取用。權重留在本機建置環境。

```sh
python3 scripts/stage_studio_models.py \
  --models-dir "$local_models_dir" \
  --resnet18 "$local_resnet18_file"
```

`--models-dir` 需要 `v5_5_scene_ranker.npz` 和 `keypointrcnn_resnet50_fpn_coco-fc266e95.pth`，如有已驗證的 `v5_1_scene_ranker.npz` 也會一併收錄。ResNet18 權重檔為 `resnet18-f37072fd.pth`。 [發行權重清單](../../src/pingpong_highlight/models/studio_manifest.json)

發布 wheel 時，以已有的 Python 建置依賴快取執行 `uv build --offline --wheel --out-dir "$wheel_dir"`。建置會再次驗證樹內的發行權重並拒絕缺失或不符的檔案。Docker 建置使用同一個檢查，從已備妥權重的 checkout 建置。

標準安裝包含 PyTorch、TorchVision、Pillow 和 PyAV。已鎖定的工作站來源仍使用 CUDA 13.0 wheel。切換前核對服務環境中的 TorchVision 偵測算子和 FFmpeg，GPU 路徑另核對 CUDA 與 NVDEC。用一部原片跑完整剪輯，再從該工作的 `analysis.json` 核對 V5.5 正式模型出處、逐候選分流與可播放的精華。

將本目錄兩個 unit 安裝到使用者的 systemd 設定，執行 daemon-reload 後啟用。應用只監聽 `127.0.0.1:18128`，SSH 使用管理端既有的 `hp-server` 別名，把 HP 的 `127.0.0.1:18127` 轉到這個端點。先從 HP loopback 核對健康端點和匿名存取限制，再啟用 [Caddy 路由](../hp/pingpong.caddy)。此路由會移除外部前綴，應用以 `PINGPONG_ROOT_PATH=/pingpong` 產生網址及 Cookie 路徑。

正式 Drive 歸檔使用一份專用的 rclone Google 登入。用這個連線建立並核對「HighlightCraft／原始影片」，將擁有者、帳號與資料夾設定放在權限 0600 的 `~/.config/highlightcraft-studio/drive.env`。啟用後以登入帳號核對 `/api/config`，並從一筆測試影片核對雲端檔案與剪輯成品。[Drive 歸檔契約](../../docs/drive-original-archive.md)

發布 Android 時，以 `android/package_release.py` 產生版本化 APK 與 `latest.json`。在 HP 的 `/srv/highlightcraft-mobile/` 先安裝並驗證 APK，已有相同版本號的檔案只能接受相同位元組。最後原子替換 `latest.json`。以正式 HTTPS 下載並比對 SHA-256。剪輯電腦離線時，HP 仍可供應手機更新。

切換工作區版本前先確認沒有進行中的上傳、剪輯或歸檔，並備份 SQLite 與相關資料。保留上個 release 和正式路由的快照。回復前先核對目前版本與資料格式，避免用舊程式操作不相容的新資料。

## 發布一批私人的實驗回看

在剪輯工作站執行以下命令。四個參數分別指向這批報表目錄、同批完成收據、正式工作區資料目錄及既有擁有者帳號。發布程式會核對資料集與合輯收據，驗證每支實片的 SHA-256，複製選入的播放媒體，最後原子替換私人索引。可用相同參數重複發布。

```sh
python3 scripts/publish_experiment_review.py \
  --reports "$review_reports" --completion "$review_completion" \
  --workspace "$studio_workspace" --owner "$review_owner"
```

擁有者登入後，在剪輯工作區按「實驗回看」。索引及影片都需要該帳號的有效瀏覽器工作階段。首頁卡片只連到工作區，工作站在私有資料目錄保存已發布的預覽。
