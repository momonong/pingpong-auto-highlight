# Google Drive 私人原片歸檔

指定工作區帳號完成一般原片上傳後，HighlightCraft 會同時排定本機剪輯與 Google Drive 歸檔。手機與網頁沿用原有 TUS 上傳。主機會保留位元組完整的本機原片供剪輯使用，另將同一份檔案複製到個人 My Drive 的 `HighlightCraft/原始影片`。公開 Google Drive 連結匯入維持原有流程。

## 主機設定

從執行 HighlightCraft 的服務或容器安裝可用的 rclone。已知 rclone v1.75.2 提供這項功能需要的 `backend query --metadata`。使用 OAuth 綁定實際擁有目的資料夾的個人 Google 帳號。建議為歸檔配置專用的 `drive.file` remote，並使用同一個 remote 建立資料夾。若既有個人 remote 已具寫入權限，也可使用它讀得到的同一組私有資料夾。請核對 rclone 官方自訂 OAuth 用戶端的說明。 [rclone Google Drive](https://rclone.org/drive/)

使用已授權的 remote，一次性建好 `HighlightCraft/原始影片`。確認上層與目標資料夾的存取權均只有擁有者。服務會核對兩層資料夾的 owner、ACL 和固定子資料夾 ID。每次重新上傳前都會做相同檢查。若 Drive 未提供必要的 owner 或 ACL metadata，歸檔會保留失敗狀態及本機原片。

五個變數必須一併設定。未設定時，現有服務繼續按原本方式接受上傳和剪輯。

| 主機環境變數 | 值 |
| --- | --- |
| `PINGPONG_DRIVE_ARCHIVE_OWNER_ID` | 對應工作區登入者的固定使用者 ID，可從已登入的 `GET /api/auth/me` 核對 |
| `PINGPONG_DRIVE_ARCHIVE_REMOTE` | 專用 rclone 設定內的 remote 名稱 |
| `PINGPONG_DRIVE_ARCHIVE_RCLONE_CONFIG` | 服務可存取的絕對路徑，指向專用的私有 rclone 設定檔 |
| `PINGPONG_DRIVE_ARCHIVE_ACCOUNT_EMAIL` | 目的資料夾擁有者的 Google 帳號 |
| `PINGPONG_DRIVE_ARCHIVE_FOLDER_ID` | 上述私有 `原始影片` 子資料夾的 ID |

rclone 設定檔帶有 OAuth 憑證。放在版本庫與應用資料備份之外，限制給服務身分存取。在 Linux 設為 `0600`，並讓 rclone 可原子更新 token。使用個人 My Drive remote，設定裡的 shared-drive、impersonation、service account 或 root override 會被拒絕。

部署前可在同一服務身分下，使用 `RcloneDriveArchiver(Settings.from_env()).verify_destination()` 唯讀確認目的地。函式成功時回傳固定資料夾 ID。

## API 與重試

- `GET /api/config` 的 `drive_archive_enabled` 表示目前透過工作區帳密登入的帳號已配置歸檔。
- `GET /api/uploads/{upload_id}` 和工作清單／工作詳細資訊的 `drive_archive` 可獨立顯示 `queued`、`archiving`、`archived`、`failed`。回應包含 `attempts`、`error`、`updated_at` 和驗證完成後的 `drive_file_id`。沒有歸檔資格或未排程時為 `null`。
- `POST /api/uploads/{upload_id}/drive-archive/retry` 由工作區登入者重排自己的失敗歸檔。若已排程、傳送中或已成功，回傳同一筆紀錄。變更目的帳號或資料夾後必須恢復原有設定，才能重試原先綁定的工作。

歸檔以單一服務程序與單一 Drive worker 執行。中斷後會重新確認相同檔名及內容，Drive 檔名含固定上傳 ID，因此同名的不同上傳可保留各自原片。Drive 檔案 ID、檔案大小、校驗值與 owner-only ACL 通過核對後才回報成功。rclone 程序自身的雲端分塊可應付短暫傳輸錯誤。重新啟動後，仍未在 Drive 完成的檔案會重送。已驗證的檔案內容若吻合，會沿用該檔案。

如果 Drive 歸檔失敗，仍可在本機進行剪輯與觀看既有成果。刪除本機工作或原片不會刪除已歸檔的 Drive 檔案。服務歸檔中的原片會暫時保護，完成或失敗後可從既有介面管理本機工作。
