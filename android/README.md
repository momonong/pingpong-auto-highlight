# HighlightCraft Android

## 從比賽中挑球分享

打開「比賽精華」，選一場比賽。每球右側的播放鍵可以試看，原片時間可用來辨認回合。勾選想傳的球，按「合成並分享」，再從 Android 分享選單選球友或通訊 App。例如勾第 5、2 球，球友會收到一支先播第 2 球、再播第 5 球的 MP4，不需要工作區帳號。只選一球時可直接「分享這一球」。

按「儲存影片」會開啟 Android 的檔案選擇器，可把同一支 MP4 存到手機的「下載」或其他資料夾。想要系統剪好的整場版本，可以直接點「分享整場精華」或「儲存整場精華」。

展開 Pixel Fold 並選定場次後，左側播放，右側則可在精華和技術資料之間切換。已勾選的球隨佈局保留。舊場次可從精華清單底端「載入更早的比賽」找回。尚未完成剪輯的比賽與 Drive 歸檔進度都在「影片庫」。

![摺疊手機展開後，右側已選兩個要分享的單球片段。畫面使用測試資料。](design/highlight-sharing-unfolded.png)

## 功能與入口

**原片歸檔與剪輯。** 在設定使用工作區帳號登入，首次連線預填 `https://momonong.me/pingpong`，可改用自己的自架工作區。從相簿分享或在「我的影片」選取原片，核對檔名後送出。當工作區為該帳號啟用了 Drive 歸檔，主機接收原片後會分別發起 Google Drive 歸檔與剪輯。剪輯詳情分別顯示兩項狀態，支援重試失敗的歸檔，以及在已有 Drive 權限時查看已歸檔的原片。

**查看進度。** 影片庫可篩選「待處理」、「進行中」與「已完成」。上傳可暫停續傳，完成後可在手機播放剪輯。已在 Drive 的影片可貼上單一檔案連結，送往工作區匯入。工作區必須有權讀取該連結。

**手動備援。** 若還沒連上剪輯工作區，或該工作區尚未啟用歸檔，可把手機暫存原片交給 Google Drive App。在 Drive 核對帳號、目的資料夾及上傳結果。使用 pCloud 可從設定切換登入方式，既有 pCloud 帳號和手機待傳紀錄可續用。

**摺疊手機。** 外螢幕採單欄，播放區位於精華清單上方。展開後可調整播放器寬度、間距與文字大小。切換尺寸或旋轉時保留所選比賽、逐球選擇與播放位置。水平分隔折線出現時，播放和操作分列上下兩側。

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

正式更新檔須使用 HighlightCraft 剪輯工作區的有效登入下載。已安裝不會附送登入 Cookie 的舊版時，先在手機瀏覽器登入正式 Studio，從工作區下載一次 APK，再交給 Android 安裝。自 0.5.0 build 11 起，可從 App 內直接檢查並下載。

按首頁的「更新」或設定的「應用程式更新」。0.5.1 起優先讀取官方 `latest-v2.json`，可顯示更新項目；舊版繼續讀取 `latest.json`。下載使用官方工作區登入，會話失效時可重新登入接續。App 會核對檔案大小、SHA-256、套件名稱、版本與簽章，再交給 Android 確認安裝。首次安裝須依 Android 提示允許 HighlightCraft 安裝更新。

維護者提高 `versionCode` 後，使用同一把 HighlightCraft 專用金鑰簽署 APK。簽章資料保存在專案外。由專案根目錄執行：

```sh
python3 android/package_release.py path/to/signed.apk path/to/output \
    --build-tools "$ANDROID_HOME/build-tools/37.0.0" \
    --note '介面全新改版' --note '支援折疊雙欄' --note '修復認證更新'
```

先把版本化 APK 放到官方站點的受保護下載路由，再切換兩份清單。兩份清單指向同一份安裝檔。`latest.json` 保留舊版接受的五個欄位，`latest-v2.json` 可另外包含 `releaseNotes`。

介面使用原生 Jetpack Compose 與系統字型。保留既有 HighlightCraft 圖示，以進度條和色調標示操作焦點，並讓原片歸檔與剪輯狀態分別對應工作區回報。
