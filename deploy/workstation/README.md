# 剪輯工作區的部署

正式入口使用 `https://momonong.me/pingpong/`。HP 的 Caddy 提供登入頁與 API 的反向代理，並直接供應簽署的 Android 更新檔。剪輯電腦執行 FastAPI、FFmpeg 和私人 Drive 歸檔。

在剪輯電腦將已審查的版本放入 `~/.local/share/highlightcraft-studio/releases/` 下的獨立目錄，從該版本執行 `uv sync --locked --no-dev` 後，讓相對符號連結 `current` 指向該目錄。帳號、上傳、剪輯和收據保存在同層的 `workspace/`。首次啟動會建立帳號 `momonong`。初始密碼位於本機私人檔案 `workspace/.admin-password`，登入後可在「帳號安全」更換。

## 部署 V5 剪輯

Studio 1.8 在剪輯工作站用 `uv sync --locked --no-dev --group train` 安裝姿態擷取所需的 PyTorch 與 TorchVision。核對服務執行環境可用 CUDA、TorchVision 偵測算子及 FFmpeg NVDEC。1.8.1 的發佈 wheel 包含通過驗收的 V5.1 分類權重，姿態擷取沿用工作區 `data/models` 裡的既有 Keypoint R-CNN 權重。

將通過五折驗收的 `v5_scene_ranker.npz` 和對應的 `keypointrcnn_resnet50_fpn_coco-fc266e95.pth` 放入私有 `workspace/models/`。切換前核對兩份檔案的 SHA-256 和檔案權限。啟用後，用一部原片跑完整剪輯，從該工作的 `analysis.json` 驗證 `algorithm_version` 為 `point-reel-v5-scene-cascade`，並核對逐候選的場景欄位及可播放的精華。缺少必要模型或可靠桌面校正時，工作會記錄警告並沿用原候選流程。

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
