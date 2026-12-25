package me.momonong.highlightcraft

import android.Manifest
import android.content.ActivityNotFoundException
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.core.content.edit
import androidx.core.net.toUri
import androidx.compose.runtime.getValue
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.window.layout.FoldingFeature
import androidx.window.layout.WindowInfoTracker
import java.net.URI

internal data class Fold(val vertical: Boolean, val startPx: Int, val endPx: Int)

internal fun sharedDriveUrl(text: String): String? {
    val tokens = Regex("""https://[^\s<>"]+""").findAll(text.take(4096))
    return tokens.map { it.value.trimEnd('.', ',', '。', ')', '）') }.firstOrNull {
        val uri = runCatching { URI(it) }.getOrNull()
        uri != null && uri.host.equals("drive.google.com", true) && uri.userInfo == null &&
            uri.port in listOf(-1, 443) && uri.rawFragment == null &&
            (uri.path.startsWith("/file/d/") || uri.path in listOf("/open", "/uc"))
    }
}

class MainActivity : ComponentActivity() {
    private val studio: StudioModel by viewModels()
    private val selectVideo = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
        if (result.resultCode == RESULT_OK) result.data?.let { data ->
            val uris = buildList {
                data.data?.let(::add)
                data.clipData?.let { clip -> for (i in 0 until clip.itemCount) clip.getItemAt(i).uri?.let(::add) }
            }.distinct()
            studio.receive(uris.map { IntakeSource(IntakeIntents.newRequestId(), it) })
        }
    }
    private val notifications = registerForActivityResult(ActivityResultContracts.RequestPermission()) {}
    private lateinit var documentSaver: HighlightDocumentSaver
    private var shareRequest = ""
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        documentSaver = HighlightDocumentSaver(this, studio)
        documentSaver.restore(savedInstanceState)
        enableEdgeToEdge()
        shareRequest = savedInstanceState?.getString("shareRequest") ?: IntakeIntents.newRequestId()
        handleShare(intent, shareRequest)
        val layouts = WindowInfoTracker.getOrCreate(this).windowLayoutInfo(this)
        setContent {
            val state by studio.screen.collectAsStateWithLifecycle()
            val layout by layouts.collectAsStateWithLifecycle(initialValue = null)
            val feature = layout?.displayFeatures?.filterIsInstance<FoldingFeature>()?.firstOrNull {
                it.isSeparating || it.occlusionType == FoldingFeature.OcclusionType.FULL
            }
            val hinge = feature?.let {
                if (it.orientation == FoldingFeature.Orientation.VERTICAL) Fold(true, it.bounds.left, it.bounds.right)
                else Fold(false, it.bounds.top, it.bounds.bottom)
            }
            CraftTheme {
                StudioApp(state, hinge, StudioActions(
                    pick = { selectVideo.launch(IntakeIntents.openVideo()) },
                    saveToDrive = { keys ->
                        val visible = studio.screen.value.films.associateBy { it.key }
                        try {
                            val originals = keys.distinct().map { key ->
                                requireNotNull(visible[key]?.driveOriginal) { "此影片已移除或正在傳送，請再確認清單。" }
                            }
                            startActivity(sendOriginalsToDrive(this, originals))
                            studio.handedToDrive()
                        } catch (_: ActivityNotFoundException) {
                            studio.notifyError("手機上找不到 Google Drive，請先安裝或啟用 Google Drive。")
                        } catch (error: Exception) {
                            studio.notifyError(error.message ?: "無法將原片交給 Google Drive。")
                        }
                    },
                    connect = studio::connect, disconnect = { studio.disconnect() }, refresh = studio::refresh,
                    phoneLogin = { studio.phoneLogin(::checkBiometric, ::authenticatePhone) },
                    openPhoneApproval = { studio.approvalUrl()?.let(::openWorkspace) },
                    cancelPhoneLink = studio::cancelPhoneLink,
                    expireSession = { studio.disconnect(expired = true) },
                    connectCloud = studio::connectCloud, verifyCloudCode = studio::verifyCloudCode,
                    requestCloudCode = studio::requestCloudCode, cancelCloudLogin = studio::cancelCloudLogin,
                    submit = { id -> askNotifications(); studio.submit(id) },
                    submitBatch = { ids -> askNotifications(); studio.submitAll(ids) },
                    retryArchive = studio::retryArchive,
                    openArchive = ::openWorkspace,
                    remove = studio::removeDraft, discard = studio::discard, transfer = { id, pause ->
                        if (!pause) askNotifications()
                        studio.transfer(id, pause)
                    },
                    importLink = studio::importLink, offerLink = studio::offerLink,
                    openedDrive = studio::openedSharedDrive,
                    acknowledge = studio::clearMessage, consumedSuggestion = studio::clearSuggestion,
                    workspace = {
                        val session = state.session
                        val url = if (session?.cloud != null) state.cloudFolderUrl ?: session.cloud.privateWebUrl else session?.base
                        openWorkspace(url)
                    }, preview = studio::preview, thumbnail = studio::thumbnail, earlierJobs = studio::loadEarlierJobs, cuts = studio.cutActions,
                    exportHighlights = { film, clips, destination, progress ->
                        val session = requireNotNull(studio.screen.value.workspaceSession) { "請先登入。" }
                        val prepared = studio.prepareHighlights(film, clips, progress)
                        try {
                            when (destination) {
                                HighlightDestination.Share -> startActivity(prepared.chooser)
                                HighlightDestination.Save -> documentSaver.launch(prepared.file, prepared.displayName, session)
                            }
                        } catch (failure: Exception) {
                            prepared.discard()
                            if (failure is ActivityNotFoundException) error(
                                if (destination == HighlightDestination.Save) "這支手機無法開啟系統檔案選擇器。"
                                else "這支手機無法開啟系統分享選單。"
                            )
                            throw failure
                        }
                    },
                ))
            }
        }
    }
    private fun askNotifications() {
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            if (!getPreferences(MODE_PRIVATE).getBoolean("notificationsAsked", false)) {
                getPreferences(MODE_PRIVATE).edit { putBoolean("notificationsAsked", true) }
                notifications.launch(Manifest.permission.POST_NOTIFICATIONS)
            }
        }
    }
    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        shareRequest = IntakeIntents.newRequestId()
        handleShare(intent, shareRequest)
    }
    override fun onSaveInstanceState(outState: Bundle) {
        documentSaver.saveState(outState)
        outState.putString("shareRequest", shareRequest)
        super.onSaveInstanceState(outState)
    }
    private fun handleShare(intent: Intent?, key: String) {
        if (intent == null || intent.action !in listOf(Intent.ACTION_SEND, Intent.ACTION_SEND_MULTIPLE)) return
        if (!studio.beginShare(key)) return
        if (intent.type == "text/plain") {
            val value = sharedDriveUrl(intent.getStringExtra(Intent.EXTRA_TEXT).orEmpty())
            if (value == null) studio.notifyError("請從 Google Drive 分享單一影片檔案的連結。")
            else studio.receiveLink(value)
        } else {
            try {
                val sources = IntakeIntents.fromShare(intent, key)
                if (sources.isEmpty()) studio.notifyError("這次分享沒有可讀取的影片，請使用「選取手機影片」。")
                else studio.receive(sources)
            }
            catch (e: Exception) { studio.notifyError(e.message ?: "無法讀取這次分享，請從相簿重新選取。") }
        }
    }
    private fun openWorkspace(base: String?) {
        if (base == null) return
        try { startActivity(Intent(Intent.ACTION_VIEW, base.toUri()).addCategory(Intent.CATEGORY_BROWSABLE)) }
        catch (_: ActivityNotFoundException) { studio.notifyError("手機上沒有可開啟此網頁的瀏覽器。") }
    }
}
