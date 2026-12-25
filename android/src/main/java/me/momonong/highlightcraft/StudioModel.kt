package me.momonong.highlightcraft

import android.app.Application
import android.graphics.Bitmap
import android.security.keystore.KeyPermanentlyInvalidatedException
import android.util.LruCache
import java.security.Signature
import androidx.core.content.edit
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import java.io.File
import java.io.IOException
import java.text.DecimalFormat
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext

internal enum class Source { Draft, Transfer, Drive, Job, Cloud }
internal enum class FilmStage(val label: String) {
    Pending("待處理"), Working("進行中"), Finished("已完成")
}
internal enum class Action { Upload, Pause, Resume, Workspace }

internal data class Film(
    val key: String,
    val id: String,
    val title: String,
    val source: Source,
    val status: String,
    val caption: String,
    val context: String,
    val fraction: Float? = null,
    val file: File? = null,
    val action: Action? = null,
    val error: Boolean = false,
    val playable: Boolean = false,
    val canDiscard: Boolean = false,
    val driveOriginal: DriveOriginal? = null,
    val stage: FilmStage = when (source) {
        Source.Draft -> FilmStage.Pending
        Source.Cloud -> FilmStage.Finished
        else -> FilmStage.Working
    },
    val archive: CraftDriveArchive? = null,
    val archiveUploadId: String? = null,
    val highlights: List<HighlightVideo> = emptyList(),
    val technical: MatchTechnicalData? = null,
    val recordingDate: String? = null,
    val playbackRevision: String? = null,
    val candidateCount: Int? = null,
    val renderedRevision: Int? = null,
    val recordingTime: String? = null,
)

/** Keep camera wall time, including its original calendar day, separate from filenames used for I/O. */
internal val Film.libraryTitle: String
    get() {
        val (date, time) = if (source == Source.Job) recordingDate to recordingTime else pixelCapture(title)
        val day = date?.replace('-', '/') ?: return title
        return if (time != null) "$day $time" else "$day · $title"
    }

internal data class StudioState(
    val session: CraftSession? = null,
    val address: String = CraftApi.DEFAULT_BASE,
    val initialized: Boolean = false,
    val films: List<Film> = emptyList(),
    val receiving: String? = null,
    val connecting: Boolean = false,
    val phoneLinked: Boolean = false,
    val phoneCode: String? = null,
    val refreshing: Boolean = false,
    val importing: Boolean = false,
    val pendingSubmit: String? = null,
    val error: String? = null,
    val syncError: String? = null,
    val message: String? = null,
    val incomingLink: String? = null,
    val openSharedDrive: Boolean = false,
    val suggestedKey: String? = null,
    val completedJobs: Map<String, String> = emptyMap(),
    val cloudChallenge: PCloudChallenge? = null,
    val cloudFolderUrl: String? = null,
    val driveArchiveEnabled: Boolean? = null,
    val retryingArchive: String? = null,
    val hasEarlierJobs: Boolean = false,
    val loadingEarlierJobs: Boolean = false,
    val historyError: String? = null,
)

internal val StudioState.workspaceSession: CraftSession? get() = session?.takeIf { it.cloud == null }

internal val StudioState.canManuallySaveToDrive: Boolean
    get() = workspaceSession == null || driveArchiveEnabled == false

internal const val CLOUD_FOLDER_LABEL = "pCloud › HighlightCraft › 原始影片"

internal fun byteLabel(bytes: Long): String {
    if (bytes < 1024) return "$bytes B"
    var n = bytes.toDouble()
    var unit = 0
    val units = listOf("B", "KiB", "MiB", "GiB", "TiB")
    while (n >= 1024 && unit < units.lastIndex) { n /= 1024; unit++ }
    return "${DecimalFormat(if (n >= 100) "0" else "0.#").format(n)} ${units[unit]}"
}

private fun uploadAmount(bytes: Long): String {
    val mib = 1024L * 1024
    return if (bytes < mib) byteLabel(bytes) else "${DecimalFormat("#,##0.0").format(bytes.toDouble() / mib)} MiB"
}

private fun draftFilm(d: IntakeDraft) = Film("draft/${d.id}", d.id, d.displayName, Source.Draft,
    "待送出", byteLabel(d.sizeBytes), "原片目前存放在這支手機。",
    file = d.file, action = Action.Upload, playable = true,
    driveOriginal = DriveOriginal(d.id, d.displayName, d.sizeBytes))

internal fun transferFilm(t: TransferItem, cloud: Boolean, progress: UploadProgress? = null): Film {
    val live = progress?.takeIf { !cloud && t.status == TransferStatus.RUNNING && it.sent in t.offset..t.size }
    val sent = live?.sent ?: t.offset
    val speed = live?.bytesPerSecond?.let { "平均 ${byteLabel(it)}/s\n" }.orEmpty()
    val (status, info, action) = when (t.status) {
        TransferStatus.READY -> Triple("等待上傳", "影片已加入佇列，可以開始傳送。", Action.Resume)
        TransferStatus.RUNNING -> if (cloud) {
            Triple("上傳中", "進度依主機已儲存的資料量計算。需要時可暫停，再從同一位置續傳。", Action.Pause)
        } else {
            Triple(if (sent == t.size) "等待工作區確認" else "上傳中",
                "${speed}工作區已確認 ${uploadAmount(t.offset)}，暫停後會從確認的位置續傳。", Action.Pause)
        }
        TransferStatus.PAUSED -> Triple("已暫停", "繼續上傳時會從伺服器確認的位置接續。", Action.Resume)
        TransferStatus.FAILED -> Triple("上傳待處理", t.error ?: "請確認網路與帳號後再試。", Action.Resume)
        TransferStatus.CREATE_UNCERTAIN -> Triple("需要核對", t.error ?: "請到工作區確認伺服器是否已建立這筆上傳。", Action.Workspace)
        TransferStatus.COMPLETED -> if (cloud) Triple("已存到 pCloud",
            "$CLOUD_FOLDER_LABEL\n${t.storedName ?: t.filename}", Action.Workspace)
            else Triple("已上傳", "原片已交給處理主機，可以在工作區查看剪輯。", Action.Workspace)
        TransferStatus.DISCARD_PENDING -> Triple("清理暫存中", "可再次清除手機上這筆傳送的暫存。", null)
        TransferStatus.DISCARDED -> Triple("已移除", "已移出這支手機的傳送清單。", null)
    }
    val stage = when (t.status) {
        TransferStatus.RUNNING, TransferStatus.DISCARD_PENDING -> FilmStage.Working
        TransferStatus.COMPLETED, TransferStatus.DISCARDED -> FilmStage.Finished
        else -> FilmStage.Pending
    }
    val caption = if (!cloud && t.status == TransferStatus.RUNNING) {
        "已送出 ${uploadAmount(sent)} / ${uploadAmount(t.size)}"
    } else "${byteLabel(t.offset)} / ${byteLabel(t.size)}"
    return Film("transfer/${t.id}", t.id, t.filename, Source.Transfer, status,
        caption, info,
        if (t.size > 0) (sent.toFloat() / t.size).coerceIn(0f, 1f) else null,
        action = action, stage = stage, error = t.status in listOf(TransferStatus.FAILED, TransferStatus.CREATE_UNCERTAIN),
        driveOriginal = if (t.status in setOf(TransferStatus.READY, TransferStatus.PAUSED,
            TransferStatus.FAILED, TransferStatus.CREATE_UNCERTAIN)) DriveOriginal(t.id, t.filename, t.size) else null,
        canDiscard = t.status in setOf(TransferStatus.READY, TransferStatus.PAUSED, TransferStatus.FAILED,
            TransferStatus.CREATE_UNCERTAIN, TransferStatus.DISCARD_PENDING))
}

internal fun jobFilm(j: CraftJob): Film {
    val waiting = j.candidateCount != null && j.previewFilename == null
    val status = when (j.status) {
        "completed" -> if (waiting) "待挑球" else "剪輯完成"
        "failed" -> "剪輯待處理"
        "queued" -> "等待剪輯"
        "processing", "running" -> "剪輯中"
        else -> j.status
    }
    val stage = when {
        j.status == "failed" -> FilmStage.Pending
        j.status == "completed" && j.driveArchive?.status?.isWorking == true -> FilmStage.Working
        j.status == "completed" -> FilmStage.Finished
        else -> FilmStage.Working
    }
    val title = j.displayTitle ?: j.recordingTime?.let { "比賽錄影 $it" } ?: "比賽錄影"
    val caption = j.displayTitle?.takeIf { j.recordingDate != null && j.recordingTime != null } ?: "HighlightCraft 剪輯"
    return Film("job/${j.id}", j.id, title, Source.Job, status, caption,
        j.error?.takeIf { it.isNotBlank() } ?: when (j.status) {
            "completed" -> if (waiting) "已找到 ${j.candidateCount} 段候選。挑好球、調整剪點後再輸出精華。" else "成品已備妥。"
            "queued" -> "原片已送達，正在等候主機處理。"
            else -> j.stage?.let { "主機回報的階段為 $it。" } ?: "主機正在處理這支影片。"
        }, j.progress.toFloat().coerceIn(0f, 1f), action = Action.Workspace, error = j.status == "failed",
        playable = j.previewFilename != null, stage = stage, archive = j.driveArchive,
        archiveUploadId = j.uploadId, highlights = j.videos.filter { it.kind != HighlightKind.Other },
        technical = j.technical, recordingDate = j.recordingDate, recordingTime = j.recordingTime, playbackRevision = j.mediaRevision,
        candidateCount = j.candidateCount, renderedRevision = j.renderedRevision)
}

private fun driveFilm(d: CraftImport): Film {
    val status = when (d.status) {
        "queued" -> "等待匯入"
        "downloading", "resolving" -> "從 Drive 匯入中"
        "completed" -> "匯入完成"
        "failed" -> "匯入待處理"
        else -> d.status
    }
    val size = d.size
    return Film("drive/${d.id}", d.id, d.filename?.takeIf(String::isNotBlank) ?: "Google Drive 影片",
        Source.Drive, status, if (size != null && size > 0) "${byteLabel(d.offset)} / ${byteLabel(size)}" else "Google Drive",
        d.error?.takeIf(String::isNotBlank) ?: "處理主機會直接從 Google Drive 取得原片。",
        if (size != null && size > 0) (d.offset.toFloat() / size).coerceIn(0f, 1f) else null,
        action = Action.Workspace, error = d.status == "failed", stage = when (d.status) {
            "completed" -> FilmStage.Finished
            "failed" -> FilmStage.Pending
            else -> FilmStage.Working
        })
}

internal class StudioModel(private val app: Application, private val cloudApi: PCloudApi) : AndroidViewModel(app) {
    constructor(app: Application) : this(app, PCloudApi())
    private val sessions = SessionStore(app)
    private val intake = IntakeRepository(app)
    private val transfers = TransferStore(app)
    private val preferences = app.getSharedPreferences("studio", 0)
    private var pendingPhone: PhoneChallenge? = null
    private val state = MutableStateFlow(StudioState(
        address = preferences.getString("address", null)?.takeIf(String::isNotBlank) ?: CraftApi.DEFAULT_BASE,
        phoneLinked = preferences.contains("phoneOwner"),
    ))
    val screen = state.asStateFlow()
    private var drafts = emptyList<IntakeDraft>()
    private var local = emptyList<TransferItem>()
    private var jobs = emptyList<CraftJob>()
    private var loadedJobPages = 1
    private val playbackCache = PlaybackCache(File(app.cacheDir, "playback"), viewModelScope)
    private val thumbnailSlots = Semaphore(2)
    private val thumbnails = LruCache<PlaybackKey, Bitmap>(32)
    private var drive = emptyList<CraftImport>()
    private var originals = emptyList<PCloudFile>()
    private var sync: Job? = null
    private var lastShare: String? = null
    private val localLock = Mutex()
    private val intakeLock = Mutex()
    private fun CraftSession.owner() = "$base\n$userId"
    fun beginShare(id: String): Boolean {
        if (lastShare == id) return false
        lastShare = id
        return true
    }

    private val ready = viewModelScope.launch {
        try {
            val restored = withContext(Dispatchers.IO) {
                pruneHighlightShares(app.cacheDir)
                playbackCache.prune()
                sessions.load()
            }
            state.update { it.copy(session = restored) }
            reloadLocal()
        } catch (e: Exception) { fail(e) }
        finally { state.update { it.copy(initialized = true) } }
        refresh()
    }
    private val observer = transfers.observe {
        viewModelScope.launch {
            val completed = local.asSequence().filter { it.status == TransferStatus.COMPLETED }.map { it.id }.toSet()
            reloadSafely()
            if (state.value.workspaceSession != null && local.any {
                    it.status == TransferStatus.COMPLETED && it.id !in completed
                }) {
                sync?.join()
                refresh()
            }
        }
    }

    init {
        viewModelScope.launch {
            TransferRuns.progress.collect {
                if (local.any { it.status == TransferStatus.RUNNING }) composeFilms()
            }
        }
    }

    private fun fail(e: Exception) {
        if (e is CancellationException) throw e
        state.update { it.copy(error = e.message?.take(350) ?: "作業未完成，請再試一次。") }
    }
    fun clearMessage() { state.update { it.copy(error = null, message = null) } }
    fun clearSuggestion() { state.update { it.copy(suggestedKey = null) } }
    fun offerLink(link: String?) { state.update { it.copy(incomingLink = link) } }
    fun receiveLink(link: String) { state.update { it.copy(incomingLink=link, openSharedDrive=true) } }
    fun openedSharedDrive() { state.update { it.copy(openSharedDrive=false) } }
    fun notifyError(message: String) { state.update { it.copy(error = message) } }
    fun highlightSaved() { state.update { it.copy(message = "影片已儲存。") } }
    fun handedToDrive() { state.update { it.copy(message = "已交給 Google Drive App。請在 Drive 確認帳號、資料夾與上傳結果。") } }
    private fun composeFilms() {
        val session = state.value.session
        val cloud = session?.cloud != null
        val knownJobs = jobs.mapTo(mutableSetOf()) { it.id }
        val transfersForDisplay = local.filterNot { it.status == TransferStatus.COMPLETED && it.jobId in knownJobs }
        val localFileIds = local.mapNotNullTo(mutableSetOf()) { it.cloudFileId }
        val remoteFilms = originals.filterNot { it.fileId in localFileIds }.map { file ->
            Film("cloud/${file.fileId}", file.fileId.toString(), file.name, Source.Cloud, "已存到 pCloud",
                byteLabel(file.size), CLOUD_FOLDER_LABEL, action = Action.Workspace)
        }
        val progress = TransferRuns.progress.value
        val films = drafts.map(::draftFilm) +
            transfersForDisplay.map { transferFilm(it, cloud, progress[it.id]) } +
            remoteFilms + drive.map(::driveFilm) + jobs.map(::jobFilm)
        val replacements = local.mapNotNull { t ->
            if (t.status == TransferStatus.COMPLETED && t.jobId in knownJobs) "transfer/${t.id}" to "job/${t.jobId}" else null
        }.toMap()
        state.update { it.copy(films = films, completedJobs = replacements,
            cloudFolderUrl = originals.firstOrNull()?.privateFolderUrl ?: local.firstNotNullOfOrNull { item -> item.cloudFolderUrl }) }
    }

    private suspend fun reloadLocal() = localLock.withLock {
        val session = state.value.session
        val (restored, items) = withContext(Dispatchers.IO) {
            val owner = session?.owner()
            if (session != null) transfers.recoverLocalDiscards(session)
            if (owner != null) intake.claimUnassigned(owner)
            val restored = intake.restore(owner) {
                session?.let(transfers::list).orEmpty().mapTo(mutableSetOf()) { it.id }
            }
            val items = session?.let(transfers::list).orEmpty()
            items.filter { it.status == TransferStatus.COMPLETED }.forEach { intake.releaseHandedOff(it.id) }
            restored to items
        }
        if (state.value.session == session) {
            drafts = restored
            local = items
            composeFilms()
        }
    }
    private suspend fun reloadSafely() { try { reloadLocal() } catch (e: Exception) { fail(e) } }

    fun connectCloud(email: String, password: CharArray) {
        cloudAction(wipe = { password.fill('\u0000') }) {
            when (val result = cloudApi.login(email.trim(), password)) {
                is PCloudLogin.SignedIn -> result.account
                is PCloudLogin.TwoFactor -> {
                    state.update { it.copy(cloudChallenge = result.challenge) }
                    null
                }
            }
        }
    }

    fun verifyCloudCode(code: CharArray, recovery: Boolean) {
        val challenge = state.value.cloudChallenge
        if (challenge == null) { code.fill('\u0000'); return }
        cloudAction(wipe = { code.fill('\u0000') }) { cloudApi.verifyCode(challenge, code, recovery) }
    }

    fun requestCloudCode(delivery: PCloudCodeDelivery) {
        val challenge = state.value.cloudChallenge ?: return
        cloudAction {
            cloudApi.requestCode(challenge, delivery)
            state.update { it.copy(message = "pCloud 已受理傳送驗證碼。") }
            null
        }
    }

    fun cancelCloudLogin() {
        if (!state.value.connecting) state.update { it.copy(cloudChallenge = null, error = null) }
    }

    private fun cloudAction(wipe: () -> Unit = {}, action: () -> PCloudAccount?) {
        if (state.value.connecting || state.value.session != null) { wipe(); return }
        state.update { it.copy(connecting = true, error = null) }
        viewModelScope.launch {
            try {
                val account = withContext(Dispatchers.IO) { action() }
                if (account != null) {
                    val session = CraftSession.fromCloud(account)
                    withContext(Dispatchers.IO) { sessions.save(session) }
                    state.update { it.copy(session = session, cloudChallenge = null, syncError = null) }
                    reloadLocal()
                    refresh()
                }
            } catch (e: Exception) { fail(e) }
            finally { wipe(); state.update { it.copy(connecting = false) } }
        }
    }

    fun connect(address: String, username: String, password: String) {
        if (state.value.connecting || state.value.session != null) return
        cancelPhoneLink()
        state.update { it.copy(connecting = true, error = null) }
        viewModelScope.launch {
            try {
                val signed = withContext(Dispatchers.IO) {
                    CraftApi(address.trim()).login(username.trim(), password).also { sessions.save(it) }
                }
                if (signed.isOfficialUpdateWorkspace &&
                    preferences.getString("phoneOwner", null) != signed.userId) resetPhone()
                preferences.edit { putString("address", signed.base) }
                state.update { it.copy(session = signed, address = signed.base, syncError = null, message = "已登入 ${signed.displayName}") }
                reloadLocal()
                refresh()
            } catch (e: Exception) { fail(e) }
            finally { state.update { it.copy(connecting = false) } }
        }
    }

    fun approvalUrl(): String? = pendingPhone?.approval?.let {
        "${CraftApi.DEFAULT_BASE}/#link-phone=$it"
    }

    fun cancelPhoneLink() {
        if (state.value.connecting) return
        pendingPhone = null
        state.update { it.copy(phoneCode = null, error = null) }
    }

    private fun resetPhone() {
        pendingPhone = null
        preferences.edit { remove("phoneOwner") }
        state.update { it.copy(phoneLinked = false, phoneCode = null) }
    }

    fun phoneLogin(checkDevice: () -> Unit, authenticate: suspend (Signature) -> Signature) {
        val screen = state.value
        val current = screen.session
        if (!screen.initialized || screen.connecting || current != null &&
            (!current.isOfficialUpdateWorkspace || screen.phoneLinked)) return
        state.update { it.copy(connecting = true, error = null) }
        viewModelScope.launch {
            try {
                checkDevice()
                val api = CraftApi()
                val challenge = pendingPhone ?: withContext(Dispatchers.IO) {
                    val key = PhoneKey.publicKey(create = !screen.phoneLinked)
                    try {
                        api.beginPhone(key, screen.phoneLinked, current)
                    } catch (error: CraftApiException) {
                        if (error.statusCode == 401 && current != null) throw ExpiredPhoneSession()
                        throw error
                    }
                }.also {
                    if (it.approval != null) {
                        pendingPhone = it
                        state.update { value -> value.copy(phoneCode = it.matchCode) }
                        return@launch
                    }
                }
                val signer = withContext(Dispatchers.IO) { PhoneKey.signer() }
                val unlocked = authenticate(signer)
                val owner = current?.userId ?: preferences.getString("phoneOwner", null)
                val signed = withContext(Dispatchers.IO) {
                    api.finishPhone(challenge, challenge.sign(unlocked)).also {
                        check(owner == null || it.userId == owner) { "帳號不符，請重新連結。" }
                        check(state.value.session === current) { "登入狀態已變更，請重試。" }
                        sessions.save(it)
                    }
                }
                pendingPhone = null
                preferences.edit { putString("address", signed.base); putString("phoneOwner", signed.userId) }
                state.update { it.copy(session = signed, address = signed.base, phoneCode = null,
                    phoneLinked = true, syncError = null, message = if (screen.phoneLinked) null else "已啟用指紋登入") }
                reloadLocal()
                refresh()
            } catch (_: PromptClosed) {
                // Cancellation leaves the current account, pending link and drafts untouched.
            } catch (error: Exception) {
                if (error is CancellationException) throw error
                val message = when {
                    error is KeyPermanentlyInvalidatedException || error is MissingPhoneKey -> {
                        resetPhone()
                        "指紋設定已變更，請重新連結手機。"
                    }
                    error is ExpiredPhoneSession -> {
                        if (current != null && state.value.session === current) {
                            sync?.cancel()
                            expireLogin(current)
                        }
                        "登入已過期，請連結這支手機。"
                    }
                    error is CraftApiException && error.statusCode == 409 ->
                        "請先在網頁確認代碼並允許登入，再回來用指紋登入。"
                    error is CraftApiException && error.statusCode == 401 -> {
                        if (pendingPhone == null) "驗證逾時，請再試一次。"
                        else {
                            resetPhone()
                            "連結已過期，請重新連結手機。"
                        }
                    }
                    error is CraftApiException && error.statusCode == 403 -> {
                        resetPhone()
                        "手機授權已失效，請重新連結。"
                    }
                    error is CraftApiException && error.statusCode == 429 -> "嘗試次數過多，請稍後再試。"
                    error is CraftApiException && error.statusCode == 404 -> "服務尚未支援指紋登入。"
                    error is java.security.GeneralSecurityException || error is java.security.ProviderException ->
                        "無法使用這支手機的指紋。請確認 Android 已設定指紋。"
                    error is java.io.IOException && error !is CraftApiException &&
                        error.javaClass == java.io.IOException::class.java -> error.message ?: "請稍後重試。"
                    else -> "未能完成指紋登入，請檢查連線後重試。"
                }
                notifyError(message)
            } finally {
                state.update { it.copy(connecting = false) }
            }
        }
    }

    fun disconnect(expired: Boolean = false) {
        val old = state.value.session ?: return
        if (state.value.connecting || state.value.pendingSubmit != null || state.value.receiving != null || state.value.importing) return
        state.update { it.copy(connecting = true) }
        sync?.cancel()
        viewModelScope.launch {
            try {
                TransferService.pauseAll(app)
                withContext(Dispatchers.IO) { sessions.clear() }
                val removePhone = !expired && old.isOfficialUpdateWorkspace && state.value.phoneLinked
                if (removePhone) resetPhone()
                state.update { it.copy(session = null, films = emptyList(), completedJobs=emptyMap(), cloudFolderUrl = null,
                    hasEarlierJobs = false, loadingEarlierJobs = false, historyError = null,
                    cloudChallenge = null, error = null, syncError = null, refreshing = false, driveArchiveEnabled = null, retryingArchive = null) }
                clearJobHistory(); drive = emptyList(); drafts = emptyList(); local = emptyList(); originals = emptyList()
                reloadLocal()
                if (expired) return@launch
                if (removePhone) {
                    try { withContext(Dispatchers.IO) { PhoneKey.forget() } }
                    catch (e: Exception) {
                        if (e is CancellationException) throw e
                        notifyError("手機金鑰未能移除，請在網頁的帳號安全解除綁定。")
                    }
                }
                try { withContext(Dispatchers.IO) {
                    if (old.cloud != null) cloudApi.logout(old.cloud) else CraftApi(old.base).logout(old)
                } }
                catch (e: Exception) {
                    if (e is CancellationException) throw e
                    state.update { it.copy(message = "已從手機登出，主機端的工作階段撤銷未獲確認。") }
                }
            } catch (e: Exception) { fail(e) }
            finally { state.update { it.copy(connecting = false) } }
        }
    }

    fun refresh() = refreshJobs(earlier = false)

    fun loadEarlierJobs() = refreshJobs(earlier = true)

    private fun refreshJobs(earlier: Boolean) {
        val session = state.value.session ?: return
        if (sync?.isActive == true || (earlier && (!state.value.hasEarlierJobs || session.cloud != null))) return
        val requestedPages = loadedJobPages + if (earlier) 1 else 0
        sync = viewModelScope.launch {
            state.update { it.copy(refreshing = true, loadingEarlierJobs = earlier, historyError = null) }
            try {
                if (session.cloud != null) {
                    val files = withContext(Dispatchers.IO) { cloudApi.listOriginals(session.cloud) }
                    if (state.value.session != session) return@launch
                    originals = files
                } else {
                    val (updatedJobs, imports, archiveEnabled) = withContext(Dispatchers.IO) {
                        val api = CraftApi(session.base)
                        val window = readJobPages(requestedPages) { offset -> api.jobsPage(session, offset = offset) }
                        Triple(window, api.driveImports(session), api.driveArchiveEnabled(session))
                    }
                    if (state.value.session != session) return@launch
                    jobs = updatedJobs.jobs
                    loadedJobPages = requestedPages
                    drive = imports
                    state.update { it.copy(driveArchiveEnabled = archiveEnabled, hasEarlierJobs = updatedJobs.nextOffset != null) }
                }
                composeFilms()
                state.update { it.copy(syncError = null) }
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                if (state.value.session == session) {
                    if ((e is CraftApiException && e.statusCode == 401) || (e is PCloudException && e.isSessionExpired)) {
                        expireLogin(session)
                    } else if (earlier) state.update { it.copy(historyError = e.message ?: "無法讀取更早的比賽。") }
                    else state.update { it.copy(syncError = e.message ?: "暫時無法更新影片清單。") }
                }
            } finally {
                if (state.value.session == session) state.update { it.copy(refreshing = false, loadingEarlierJobs = false) }
            }
        }
    }

    private suspend fun expireLogin(session: CraftSession) {
        TransferService.pauseAll(app)
        withContext(Dispatchers.IO) { sessions.clearIfCurrent(session) }
        if (state.value.session !== session) return
        state.update { it.copy(session = null, films = emptyList(), completedJobs = emptyMap(), refreshing = false,
            hasEarlierJobs = false, loadingEarlierJobs = false, historyError = null,
            syncError = null, cloudFolderUrl = null, driveArchiveEnabled = null, retryingArchive = null,
            error = when {
                !session.isOfficialUpdateWorkspace -> "請重新登入以繼續上傳。"
                it.phoneLinked -> "請用指紋重新登入。"
                else -> "請重新連結以繼續上傳。"
            }) }
        clearJobHistory()
        drive = emptyList(); drafts = emptyList(); local = emptyList(); originals = emptyList()
        reloadSafely()
    }

    private suspend fun clearJobHistory() {
        loadedJobPages = 1
        jobs = emptyList()
        thumbnails.evictAll()
        playbackCache.clear()
    }

    fun receive(sources: List<IntakeSource>) {
        if (sources.isEmpty()) return
        viewModelScope.launch {
            ready.join()
            intakeLock.withLock {
                val shareSession = state.value.session
                val owner = shareSession?.owner()
                try {
                    for ((index, source) in sources.withIndex()) {
                        val label = "正在準備第 ${index + 1} / ${sources.size} 支影片"
                        state.update { it.copy(receiving = label) }
                        val d = try {
                            intake.add(source.uri, source.id, owner) { bytes, total ->
                                state.update { it.copy(receiving = if (total != null && total > 0) "$label · ${byteLabel(bytes)} / ${byteLabel(total)}" else "$label · ${byteLabel(bytes)}") }
                            }
                        } catch (e: IntakeException) {
                            if (e.reason !in setOf(IntakeFailure.ALREADY_HANDED_OFF, IntakeFailure.DISCARDED, IntakeFailure.NOT_OWNER)) fail(e)
                            continue
                        }
                        reloadLocal()
                        if (index == 0) state.update { it.copy(suggestedKey = "draft/${d.id}") }
                    }
                } catch (e: Exception) { fail(e) }
                finally {
                    state.update { it.copy(receiving = null) }
                    reloadSafely()
                }
            }
        }
    }

    fun submit(id: String) = submitAll(listOf(id))

    fun submitAll(ids: List<String>) {
        val session = state.value.session ?: return
        if (state.value.pendingSubmit != null || state.value.connecting) return
        val selected = ids.distinct().filter { id -> drafts.any { it.id == id } }
        val first = selected.firstOrNull() ?: return
        state.update { it.copy(pendingSubmit = first, error = null) }
        viewModelScope.launch {
            try {
                val handed = selected.filter { handoffAndStart(it, session) }
                if (handed.isNotEmpty()) state.update { it.copy(suggestedKey = "transfer/${handed.first()}") }
            } catch (e: Exception) { fail(e) }
            finally { state.update { it.copy(pendingSubmit = null) }; reloadSafely() }
        }
    }

    private suspend fun handoffAndStart(id: String, session: CraftSession): Boolean {
        val handed = intake.handoff(id, session.owner()) { draft ->
            withContext(Dispatchers.IO) {
                transfers.enqueue(session, draft.file, draft.displayName, draft.mimeType, draft.id)
            }
        }
        if (handed) TransferService.start(app, id)
        return handed
    }
    fun removeDraft(id: String) {
        if (state.value.pendingSubmit != null || drafts.none { it.id == id }) return
        val owner = state.value.session?.owner()
        viewModelScope.launch { try { intake.delete(id, owner); reloadLocal() } catch (e: Exception) { fail(e) } }
    }
    fun transfer(id: String, pause: Boolean) {
        try { if (pause) TransferService.pause(app, id) else TransferService.start(app, id) }
        catch (e: Exception) { fail(e) }
    }
    fun discard(id: String) {
        val session = state.value.session ?: return
        viewModelScope.launch {
            try {
                val done = withContext(Dispatchers.IO) { transfers.discardLocal(session,id) }
                if (!done) notifyError("請先暫停這筆上傳，再清除手機暫存。")
                reloadLocal()
            } catch (e: Exception) { fail(e) }
        }
    }
    fun retryArchive(uploadId: String) {
        val session = state.value.workspaceSession ?: return
        if (state.value.retryingArchive != null || state.value.connecting) return
        state.update { it.copy(retryingArchive = uploadId) }
        viewModelScope.launch {
            try {
                withContext(Dispatchers.IO) { CraftApi(session.base).retryArchive(session, uploadId) }
                sync?.join()
                if (state.value.workspaceSession == session) refresh()
            } catch (e: Exception) { fail(e) }
            finally { state.update { it.copy(retryingArchive = null) } }
        }
    }

    fun importLink(value: String) {
        val session = state.value.session ?: return
        if (session.cloud != null) { notifyError("Drive 連結匯入需要連上剪輯主機。"); return }
        if (state.value.importing) return
        state.update { it.copy(importing = true, error = null) }
        viewModelScope.launch {
            try {
                val result = withContext(Dispatchers.IO) { CraftApi(session.base).importDrive(session, value.trim()) }
                if (state.value.session == session) {
                    drive = listOf(result) + drive.filterNot { it.id == result.id }
                    composeFilms()
                    state.update { it.copy(incomingLink = null, suggestedKey = "drive/${result.id}", message = "已送出 Drive 匯入") }
                    refresh()
                }
            } catch (e: Exception) { fail(e) }
            finally { state.update { it.copy(importing = false) } }
        }
    }
    private suspend fun <T> mediaRequest(block: (ApiCancellation) -> T): T = withContext(Dispatchers.IO) {
        suspendCancellableCoroutine { request ->
            val cancellation = ApiCancellation()
            request.invokeOnCancellation { cancellation.cancel() }
            request.resumeWith(runCatching { block(cancellation) })
        }
    }

    val cutActions = CutActions(
        loadOrSave = { film, edit ->
            withCutSession(film) { api, session, cancel -> api.cuts(session, film.id, edit, cancel) }
        },
        render = { film, sheet ->
            withCutSession(film) { api, session, cancel -> api.confirmCuts(session, film.id, sheet, cancel) }
            state.update { it.copy(message = "已送出精華，完成後可在比賽精華播放和分享。") }
            refresh()
        },
        preview = { film, range, progress ->
            val viewer = requireNotNull(state.value.workspaceSession)
            val key = PlaybackKey(viewer.owner(), film.id, "cut-${range.start}-${range.end}", range.generation)
            val file = playbackCache.open(key, progress) { file, update ->
                withCutSession(film) { api, session, cancel ->
                    check(session == viewer)
                    api.downloadCut(session, film.id, range, file, cancel, update)
                }
            }
            check(state.value.workspaceSession == viewer && viewer.expiresAt > System.currentTimeMillis())
            file
        }
    )

    private suspend fun <T> withCutSession(film: Film,
        request: (CraftApi, CraftSession, ApiCancellation) -> T): T {
        check(film.source == Source.Job && film.candidateCount != null)
        val session = requireNotNull(state.value.workspaceSession) { "請先登入。" }
        check(session.expiresAt > System.currentTimeMillis()) { "請重新登入後繼續。" }
        val result = mediaRequest { cancel -> request(CraftApi(session.base), session, cancel) }
        check(session == state.value.workspaceSession) { "已切換帳號。" }
        return result
    }

    suspend fun thumbnail(film: Film): Bitmap? = thumbnailSlots.withPermit {
        loadThumbnail(film)
    }

    private suspend fun loadThumbnail(film: Film): Bitmap? {
        val session = state.value.session
        val owner = session?.owner().orEmpty()
        val localKey = PlaybackKey(owner, film.id, "source", null)
        val key = when (film.source) {
            Source.Draft -> localKey.takeIf { drafts.any { it.id == film.id } }
            Source.Transfer -> localKey.takeIf { local.any { it.id == film.id } }
            Source.Job -> {
                if (session == null || session.cloud != null || session.expiresAt <= System.currentTimeMillis()) return null
                val job = jobs.firstOrNull { it.id == film.id && it.mediaRevision == film.playbackRevision } ?: return null
                val name = job.previewFilename ?: return null
                // Reuse a frame from this phone even after a successful transfer releases its original.
                local.firstOrNull { it.jobId == job.id }?.let {
                    thumbnails.get(localKey.copy(job = it.id))?.let { frame -> return frame }
                }
                PlaybackKey(owner, job.id, name, job.mediaRevision)
            }
            else -> null
        } ?: return null
        thumbnails.get(key)?.let { return it }
        val frame = try {
            mediaRequest { cancellation ->
                when (film.source) {
                    Source.Draft -> film.file?.libraryFrame()
                    Source.Transfer -> transfers.source(film.id).libraryFrame()
                    else -> {
                        val viewer = requireNotNull(session)
                        val api = CraftApi(viewer.base)
                        playbackCache.cachedFile(key)?.libraryFrame() ?: ThumbnailSource { start, etag ->
                            api.thumbnailBlock(viewer, key.job, key.filename, start, etag, cancellation)
                        }.use { source -> readFilmFrame(256, 144) { setDataSource(source) } }
                    }
                }
            }
        } catch (_: IOException) {
            null // A failed thumbnail request does not affect the transfer or playback controls.
        }
        if (state.value.session !== session || frame == null) return null
        thumbnails.put(key, frame)
        return frame
    }

    suspend fun preview(film: Film, video: HighlightVideo?, progress: (Long, Long?) -> Unit): PlaybackMedia {
        if (film.source == Source.Draft) {
            return PlaybackMedia(requireNotNull(drafts.firstOrNull { it.id == film.id }?.file))
        }
        val session = requireNotNull(state.value.workspaceSession) { "請先登入。" }
        val job = requireNotNull(jobs.firstOrNull { it.id == film.id }) { "這場比賽已不在影片庫。" }
        val name = if (video == null) requireNotNull(job.previewFilename) { "這支影片還沒有可播放的成品。" }
            else job.videos.firstOrNull { it.filename == video.filename }?.filename ?: error("這段影片已不在成品清單。")
        fun checkViewer() {
            check(state.value.workspaceSession == session) { "已切換帳號。" }
            check(session.expiresAt > System.currentTimeMillis()) { "請重新登入後繼續。" }
        }
        checkViewer()
        val key = PlaybackKey(session.owner(), job.id, name, job.mediaRevision)
        val media = playbackCache.open(key, progress) { file, update ->
            val scope = currentCoroutineContext()
            mediaRequest { cancellation ->
                CraftApi(session.base).downloadPreview(session, film.id, name, file, cancellation) { bytes, total ->
                    scope.ensureActive()
                    checkViewer()
                    update(bytes, total)
                }
                scope.ensureActive()
                checkViewer()
            }
        }
        checkViewer()
        return media
    }

    suspend fun prepareHighlights(film: Film, names: List<String>, progress: (String) -> Unit): PreparedHighlightShare {
        val session = requireNotNull(state.value.workspaceSession) { "請先登入。" }
        val job = requireNotNull(jobs.firstOrNull { it.id == film.id }) { "這場比賽已不在影片庫。" }
        val wanted = names.toSet()
        val clips = job.videos.filter { it.kind != HighlightKind.Other && it.filename in wanted }
        require(clips.isNotEmpty() && clips.size == wanted.size) { "部分精華已變更，請重新選取。" }
        val scope = currentCoroutineContext()
        var prepared: PreparedHighlightShare? = null
        try {
            val result = mediaRequest { cancellation ->
                val api = CraftApi(session.base)
                prepareHighlightShare(app, film.title, clips) { file ->
                    fun checkOwner() {
                        scope.ensureActive()
                        check(state.value.workspaceSession == session) { "已切換帳號。" }
                    }
                    checkOwner()
                    progress(if (clips.size > 1) "正在合成 ${clips.size} 球…" else "正在準備影片…")
                    api.downloadHighlights(session, job.id, clips.map { it.filename }, file, cancellation) { bytes, total ->
                        checkOwner()
                        if (total != null && total > 0) progress("正在下載影片 · ${bytes * 100 / total}%")
                    }
                    checkOwner()
                }.also { prepared = it }
            }
            check(state.value.session == session) { "已切換帳號。" }
            return result
        } catch (failure: Exception) {
            prepared?.discard()
            throw failure
        }
    }
    override fun onCleared() { observer.close() }
}
