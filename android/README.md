# HighlightCraft Android

0.2.3 採用「精采回合定格」桌面圖示，提供彩色與 Pixel 主題單色版本。[圖示向量原稿](design/launcher-selected-frame/highlightcraft.svg)

安裝後在「設定」登入自己的 pCloud 帳號。App 內建 pCloud 美國與歐洲的官方 HTTPS 入口，依帳號使用的資料區域連線。啟用雙重驗證的帳號會看到驗證碼畫面。App 以 Android Keystore 加密保存登入憑證。

**從相簿分享。** 登入 pCloud 後，在相簿選取一支或多支影片，分享給 HighlightCraft。App 備妥原片後會自動上傳到該帳號的 `/HighlightCraft/原始影片/`。手機先在 App 私有儲存空間暫存完整原片，請預留對應容量。上傳可從 App 或通知暫停，再用同一個帳號續傳。pCloud 確認檔案長度和校驗值後，App 會釋放自己的暫存，相簿保留原片。在 App 內「選取手機影片」則可先預覽，再按「上傳這支影片」。

**原片與剪輯。** 「已存到 pCloud」表示該帳號的私人資料夾已收到原片。資料夾與檔名均可在傳送詳情核對。伺服器剪輯需要另外接通 HighlightCraft 處理主機。已使用自架主機的安裝會沿用原登入與佇列，也可從「連接既有剪輯主機」進入。連上主機後可以直接送出剪輯工作、匯入已有的 Google Drive 單檔連結、查看處理進度和播放成品。主機須能讀取要匯入的 Drive 連結。

**摺疊手機。** 外螢幕以清單進入詳情，展開後可同時看錄影清單與選中影片。Jetpack WindowManager 回報水平分隔折線時，詳情與操作清單分列在上下兩側。選取與表單狀態隨佈局延續。局部影片預覽、字級、系統返回和檔案選取皆使用 Android 原生元件。

## 建置與驗證

本目錄為獨立的 Gradle Android 專案，使用 JDK 17、Android SDK 37 與專案的 Gradle Wrapper。從本目錄執行：

```sh
./gradlew testDebugUnitTest lintDebug assembleRelease
```

如需執行跨前後端續傳測試，用有此專案後端相依套件的 Python，並讓系統能找到 FFmpeg。從專案根目錄執行以下指令。它會在 loopback 啟動臨時 FastAPI、建立兩個臨時帳號與一段合成影片、注入傳輸中斷，結束時釋放測試服務。可用 `--backend-root` 指向欲驗證的其他原始碼版本。普通單元測試時這一項按環境略過。

```sh
.venv/bin/python android/verify_backend.py --backend-root . -- android/gradlew -p android testDebugUnitTest
```

## 安裝檔與應用程式更新

私人發行版在建置時從 Gradle 屬性 `highlightcraftDriveFileId` 讀取更新檔的 ID。維護者可在使用者自己的 Gradle 設定或建置環境變數 `ORG_GRADLE_PROJECT_highlightcraftDriveFileId` 提供。手機端已內建更新位置。自行建置且未指定 Drive 時，已連接的剪輯主機仍可提供工作區更新。

首次安裝或從 0.1.0 升級，請在 Pixel 下載私人 Google Drive 裡的 APK，依 Android 提示安裝。0.2.0 起，「設定 → 在 Google Drive 開啟更新」會直接開啟同一份私人 APK。使用有權讀取該檔案的 Google 帳號。每次交付以 Drive 的檔案版本更新內容，保留同一個檔案 ID 與存取權限。

維護者產生新版時，提高 Gradle 的版本號與 versionCode，使用同一把 HighlightCraft 專用金鑰簽署 release APK。簽章資料保存在專案外。以 Android SDK 的 `apksigner` 確認簽章後，可以為已連線的自架工作區另外產生更新檔。

```sh
python3 android/package_release.py path/to/signed.apk path/to/output --build-tools "$ANDROID_HOME/build-tools/37.0.0"
```

將輸出中的 APK 和最新版本資訊放到已授權的同一工作區更新目錄。先放 APK，最後才切換 latest.json。App 會比對檔案大小、SHA-256、套件 ID、版本與安裝中的簽章，然後交由 Android 系統確認安裝。

介面採用原生 Compose 與系統字型，沿用 PixelReceipt 場景中的「分享 → 核對 → 交付個人帳號」和 Notes 的裝置端更新流程。視覺採用 design-taste-frontend 的 Achromatic ledger（seed 922421411），以藍色標示已傳資料，搭配 UI/UX Pro Max 的可操作尺寸、可存取表單及深淺色對比。正式版的畫面由該帳號與裝置的資料產生。
