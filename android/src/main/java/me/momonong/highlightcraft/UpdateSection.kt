package me.momonong.highlightcraft

import android.app.Activity
import android.app.Application
import android.content.ActivityNotFoundException
import android.content.Intent
import android.content.pm.PackageInstaller
import android.os.Bundle
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Surface
import androidx.compose.material3.TextButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.SavedStateHandle
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.compose.viewModel
import java.io.IOException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

internal sealed interface UpdateState {
    data object Idle : UpdateState
    data object Checking : UpdateState
    data object Current : UpdateState
    data object Installed : UpdateState
    data object Unpublished : UpdateState
    data class Available(val release: UpdateRelease) : UpdateState
    data class Downloading(
        val release: UpdateRelease,
        val bytes: StateFlow<Long>,
        val session: CraftSession?,
        val automaticRetry: Boolean,
    ) : UpdateState
    data class SignInRequired(
        val release: UpdateRelease,
        val message: String,
        val rejected: CraftSession?,
        val automaticRetryUsed: Boolean,
        val waiting: Boolean = false,
    ) : UpdateState
    data class Failed(val message: String) : UpdateState
    data class Ready(
        val apk: VerifiedUpdate,
        val allowed: Boolean,
        val pending: UpdateSystemAction? = null,
        val notice: String? = null,
        val intent: Intent? = null,
    ) : UpdateState
}

internal enum class UpdateSystemAction { PREPARING, SETTINGS, INSTALLER }

internal class UpdateViewModel(
    application: Application,
    private val savedState: SavedStateHandle,
    private val client: UpdateClient = UpdateClient(application.packageName),
    private val isCurrentSession: (CraftSession) -> Boolean = SessionStore(application)::isCurrent,
    private val readRelease: suspend () -> UpdateRelease? = client::check,
) : AndroidViewModel(application) {
    constructor(application: Application, savedState: SavedStateHandle) :
        this(application, savedState, client = UpdateClient(application.packageName))

    constructor(application: Application, readRelease: suspend () -> UpdateRelease?) :
        this(application, SavedStateHandle(), readRelease = readRelease)

    private val installer = UpdateInstaller(application)
    private val cache = UpdatePackageStore(application.cacheDir, installer::verify)
    private val packageName = application.packageName
    private val state = MutableStateFlow(restorePending())
    private var downloadJob: Job? = null
    val status = state.asStateFlow()

    init {
        viewModelScope.launch(Dispatchers.IO) { cache.removeExpired() }
    }

    private fun restorePending(): UpdateState {
        val stored = savedState.get<Bundle>(SYSTEM_UPDATE) ?: return UpdateState.Idle
        val version = stored.getInt("code")
        val size = stored.getLong("bytes")
        val name = stored.getString("name")
        val sha256 = stored.getString("sha256")
        val file = stored.getString("file")?.let(cache::existingVerifiedFile)
        val action = when (stored.getString("action")) {
            UpdateSystemAction.SETTINGS.name -> UpdateSystemAction.SETTINGS
            UpdateSystemAction.INSTALLER.name -> UpdateSystemAction.INSTALLER
            else -> null
        }
        if (version <= BuildConfig.VERSION_CODE || size !in 1..MAX_UPDATE_APK_BYTES || name == null ||
            sha256 == null || !sha256.matches(Regex("[0-9a-f]{64}")) || file == null || action == null) {
            savedState.remove<Bundle>(SYSTEM_UPDATE)
            return UpdateState.Idle
        }
        val release = UpdateRelease(packageName, version, name, size, sha256)
        return UpdateState.Ready(VerifiedUpdate(release, file), installer.canInstall(), pending = action)
    }

    fun check() {
        work(UpdateState.Checking) {
            val release = readRelease()
            when {
                release == null -> UpdateState.Unpublished
                release.versionCode <= BuildConfig.VERSION_CODE -> UpdateState.Current
                else -> UpdateState.Available(release)
            }
        }
    }

    fun download(release: UpdateRelease, session: CraftSession?) {
        if ((state.value as? UpdateState.Available)?.release != release) return
        download(release, session, automaticRetry = false)
    }

    private fun download(release: UpdateRelease, session: CraftSession?, automaticRetry: Boolean) {
        val bytes = MutableStateFlow(0L)
        val downloading = UpdateState.Downloading(release, bytes.asStateFlow(), session, automaticRetry)
        downloadJob = work(downloading, onComplete = ::requestInstallation) {
            val login = requireUpdateSession(session)
            requireCurrentLogin(login)
            val apk = client.download(release, cache, login) { received ->
                if (received * 100 / release.sizeBytes > bytes.value * 100 / release.sizeBytes) {
                    bytes.value = received
                }
            }
            try {
                requireCurrentLogin(login)
                UpdateState.Ready(apk, installer.canInstall())
            } catch (error: Exception) {
                apk.file.delete()
                throw error
            }
        }
    }

    private suspend fun requireCurrentLogin(session: CraftSession) {
        if (!withContext(Dispatchers.IO) { isCurrentSession(session) }) {
            throw UpdateSignInRequired("工作區登入已變更，請登入官方剪輯工作區後再試。")
        }
    }

    fun beginReauthentication(session: CraftSession?): Boolean {
        val required = state.value as? UpdateState.SignInRequired ?: return false
        if (session != null && session.isFreshUpdateLogin(required.rejected)) {
            resumeAfterLogin(required, session)
            return false
        }
        state.value = required.copy(waiting = true)
        return true
    }

    fun cancelReauthentication() {
        val required = state.value as? UpdateState.SignInRequired ?: return
        if (required.waiting) state.value = required.copy(waiting = false)
    }

    fun onWorkspaceSessionChanged(session: CraftSession?): Boolean {
        val current = state.value
        if (current is UpdateState.Downloading && current.session != null &&
            session?.sameLogin(current.session) != true) {
            downloadJob?.cancel()
            state.value = current.signInRequired("工作區登入已變更，下載已停止。")
            return false
        }
        if (current !is UpdateState.SignInRequired || !current.waiting ||
            session == null || !session.isFreshUpdateLogin(current.rejected)) return false
        resumeAfterLogin(current, session)
        return true
    }

    private fun resumeAfterLogin(required: UpdateState.SignInRequired, session: CraftSession) {
        if (required.automaticRetryUsed) {
            state.value = UpdateState.Available(required.release)
        } else {
            download(required.release, session, automaticRetry = true)
        }
    }

    private fun UpdateState.Downloading.signInRequired(message: String) =
        UpdateState.SignInRequired(release, message, session?.takeIf { it.isOfficialUpdateWorkspace }, automaticRetry)

    private fun work(busy: UpdateState, onComplete: () -> Unit = {}, block: suspend () -> UpdateState): Job? {
        val current = state.value
        if (current == UpdateState.Checking || current is UpdateState.Downloading || current is UpdateState.Ready) return null
        state.value = busy
        return viewModelScope.launch {
            state.value = try {
                block()
            } catch (error: CancellationException) {
                throw error
            } catch (error: UpdateSignInRequired) {
                if (busy is UpdateState.Downloading) busy.signInRequired(error.message.orEmpty())
                else UpdateState.Failed(error.message.orEmpty())
            } catch (error: UpdateFailure) {
                UpdateState.Failed(error.message.orEmpty())
            } catch (_: IOException) {
                UpdateState.Failed(if (busy == UpdateState.Checking)
                    "無法連上更新服務，請檢查網路後重試。"
                else "無法完成下載，請檢查網路與儲存空間後重試。")
            } catch (_: Exception) {
                UpdateState.Failed("無法完成更新，請稍後重試。")
            }
            onComplete()
        }
    }

    fun requestInstallation() {
        val ready = state.value as? UpdateState.Ready ?: return
        if (ready.pending != null) return
        state.value = ready.copy(pending = UpdateSystemAction.PREPARING, notice = null)
        viewModelScope.launch {
            try {
                val allowed = installer.canInstall()
                val intent = if (allowed) {
                    withContext(Dispatchers.IO) { installer.installIntent(ready.apk) }
                } else {
                    installer.settingsIntent()
                }
                state.value = ready.copy(
                    allowed = allowed,
                    pending = if (allowed) UpdateSystemAction.INSTALLER else UpdateSystemAction.SETTINGS,
                    notice = null,
                    intent = intent,
                )
            } catch (error: CancellationException) {
                throw error
            } catch (_: ActivityNotFoundException) {
                state.value = ready.copy(notice = "無法開啟 Android 的安裝或權限設定。")
            } catch (_: SecurityException) {
                state.value = ready.copy(notice = "Android 已限制此裝置的更新安裝。")
            } catch (error: UpdateFailure) {
                if (installer.canInstall()) {
                    ready.apk.file.delete()
                    state.value = UpdateState.Failed(error.message.orEmpty())
                } else {
                    state.value = ready.copy(allowed = false, notice = "請先允許此來源安裝 App。")
                }
            } catch (_: IOException) {
                ready.apk.file.delete()
                state.value = UpdateState.Failed("無法讀取更新檔，請重新下載。")
            } catch (_: Exception) {
                state.value = ready.copy(notice = "無法啟動安裝，請稍後再試。")
            }
        }
    }

    fun takeSystemIntent(): Intent? {
        val ready = state.value as? UpdateState.Ready ?: return null
        val intent = ready.intent ?: return null
        val release = ready.apk.release
        savedState[SYSTEM_UPDATE] = Bundle().apply {
            putInt("code", release.versionCode)
            putLong("bytes", release.sizeBytes)
            putString("name", release.versionName)
            putString("sha256", release.sha256)
            putString("file", ready.apk.file.name)
            putString("action", ready.pending?.name)
        }
        state.value = ready.copy(intent = null)
        return intent
    }

    fun onLaunchFailure(failure: RuntimeException) {
        val ready = state.value as? UpdateState.Ready ?: return
        val message = when (failure) {
            is ActivityNotFoundException -> "無法開啟 Android 的安裝或權限設定。"
            is SecurityException -> "Android 已限制此裝置的更新安裝。"
            else -> "無法啟動安裝，請稍後再試。"
        }
        savedState.remove<Bundle>(SYSTEM_UPDATE)
        state.value = ready.copy(pending = null, intent = null, notice = message)
    }

    fun onSystemReturn(resultCode: Int, result: Intent?) {
        val ready = state.value as? UpdateState.Ready ?: return
        val allowed = installer.canInstall()
        savedState.remove<Bundle>(SYSTEM_UPDATE)
        when (ready.pending) {
            UpdateSystemAction.SETTINGS -> {
                state.value = ready.copy(allowed = allowed, pending = null,
                    notice = if (allowed) null else "尚未允許此來源安裝 App。")
                if (allowed) requestInstallation()
            }
            UpdateSystemAction.INSTALLER -> {
                val notice = installationNotice(resultCode, result)
                if (notice == null) {
                    ready.apk.file.delete()
                    state.value = UpdateState.Installed
                } else {
                    state.value = ready.copy(allowed = allowed, pending = null, notice = notice)
                }
            }
            else -> Unit
        }
    }

    override fun onCleared() {
        val ready = state.value as? UpdateState.Ready ?: return
        if (ready.pending != UpdateSystemAction.INSTALLER) ready.apk.file.delete()
    }

    private companion object {
        const val SYSTEM_UPDATE = "pending-system-update"
    }

}

internal fun installationNotice(resultCode: Int, result: Intent?): String? {
    val status = result?.getIntExtra(PackageInstaller.EXTRA_STATUS, PackageInstaller.STATUS_SUCCESS)
    return when {
        status == PackageInstaller.STATUS_FAILURE_BLOCKED -> "Android 的安全防護或裝置政策已封鎖這次更新。"
        resultCode == Activity.RESULT_OK && (status == null || status == PackageInstaller.STATUS_SUCCESS) -> null
        resultCode == Activity.RESULT_FIRST_USER || (status != null && status > PackageInstaller.STATUS_SUCCESS) ->
            "Android 回報安裝失敗。"
        else -> "Android 未完成這次安裝。"
    }
}

@Composable
internal fun UpdateSection(updater: UpdateViewModel = viewModel(), compact: Boolean = false, session: CraftSession? = null) {
    var open by rememberSaveable { mutableStateOf(false) }
    UpdateTrigger(compact) { open = true; updater.openPrompt() }
    UpdatePrompt(updater, open, session) { open = false }
}

internal fun UpdateViewModel.openPrompt() {
    when (status.value) {
        is UpdateState.Ready, is UpdateState.Available, is UpdateState.SignInRequired -> Unit
        else -> check()
    }
}

@Composable
internal fun UpdateTrigger(compact: Boolean, open: () -> Unit) {
    TextButton(onClick = open, modifier = Modifier.semantics {
        if (compact) contentDescription = "應用程式更新"
    }) { Text(if (compact) "更新" else "應用程式更新") }
}

@Composable
internal fun UpdatePrompt(
    updater: UpdateViewModel,
    open: Boolean,
    session: CraftSession? = null,
    onReauthenticate: ((CraftSession?) -> Unit)? = null,
    onResumeUpdate: (() -> Unit)? = null,
    close: () -> Unit,
) {
    val current by updater.status.collectAsStateWithLifecycle()
    val system = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) {
        updater.onSystemReturn(it.resultCode, it.data)
    }
    val launchRequest = (current as? UpdateState.Ready)?.intent
    LaunchedEffect(launchRequest) {
        if (launchRequest == null) return@LaunchedEffect
        val intent = updater.takeSystemIntent() ?: return@LaunchedEffect
        try {
            system.launch(intent)
        } catch (failure: RuntimeException) {
            updater.onLaunchFailure(failure)
        }
    }
    val waitingForLogin = (current as? UpdateState.SignInRequired)?.waiting == true
    LaunchedEffect(session, waitingForLogin) {
        if (updater.onWorkspaceSessionChanged(session)) onResumeUpdate?.invoke()
    }
    if (!open) return
    val state = current
    val installing = state is UpdateState.Downloading || state is UpdateState.Ready && state.pending != null
    val release = when (state) {
        is UpdateState.Available -> state.release
        is UpdateState.Downloading -> state.release
        is UpdateState.SignInRequired -> state.release
        is UpdateState.Ready -> state.apk.release
        else -> null
    }
    val message = when (state) {
        UpdateState.Idle, UpdateState.Checking -> "正在檢查官方更新…"
        UpdateState.Unpublished -> "官方更新尚未提供。"
        UpdateState.Current -> "目前已是最新發布版本。"
        UpdateState.Installed -> "Android 已完成安裝。"
        is UpdateState.Available, is UpdateState.Downloading -> null
        is UpdateState.SignInRequired -> state.message
        is UpdateState.Failed -> state.message
        is UpdateState.Ready -> state.notice ?: when {
            state.pending == UpdateSystemAction.PREPARING -> "正在核對安裝檔與簽章…"
            state.allowed -> "已驗證版本 ${state.apk.release.versionName}，安裝時請在 Android 確認。"
            else -> "已驗證版本 ${state.apk.release.versionName}。首次安裝需允許 HighlightCraft 安裝更新。"
        }
    }
    AlertDialog(onDismissRequest = { if (!installing) close() }, title = {
        Text(release?.let { "發現新版本 ${it.versionName} (Build ${it.versionCode})" } ?: "版本更新",
            Modifier.semantics { heading() })
    }, text = {
        Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(16.dp)) {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("目前版本 ${BuildConfig.VERSION_NAME} (Build ${BuildConfig.VERSION_CODE})",
                    style = MaterialTheme.typography.bodyMedium)
                if (state is UpdateState.Available) {
                    Text("下載大小 ${byteLabel(state.release.sizeBytes)}", style = MaterialTheme.typography.bodyMedium)
                }
            }
            if (state is UpdateState.Available && state.release.releaseNotes.isNotEmpty()) {
                UpdateNotes(state.release.releaseNotes)
            }
            if (message != null) {
                Text(message, Modifier.semantics { liveRegion = LiveRegionMode.Polite },
                    color = if (state is UpdateState.Failed || state is UpdateState.SignInRequired) {
                        MaterialTheme.colorScheme.error
                    } else MaterialTheme.colorScheme.onSurfaceVariant)
            }
            if (state is UpdateState.Downloading) UpdateDownloadProgress(state)
            if (state == UpdateState.Checking ||
                state is UpdateState.Ready && state.pending == UpdateSystemAction.PREPARING
            ) LinearProgressIndicator(Modifier.fillMaxWidth())
        }
    }, confirmButton = {
        when (state) {
            is UpdateState.Available -> Button(onClick = { updater.download(state.release, session) }) { Text("立即更新") }
            is UpdateState.SignInRequired -> if (onReauthenticate != null) {
                Button(onClick = {
                    if (updater.beginReauthentication(session)) onReauthenticate(state.rejected)
                }) { Text(if (state.rejected == null) "登入工作區" else "重新登入") }
            }
            is UpdateState.Failed -> Button(onClick = updater::check) { Text("重試") }
            is UpdateState.Ready -> Button(onClick = { updater.requestInstallation() },
                enabled = state.pending == null) { Text(if (state.allowed) "安裝更新" else "允許安裝") }
            else -> Unit
        }
    }, dismissButton = { TextButton(onClick = close, enabled = !installing) { Text("關閉") } })
}

@Composable
private fun UpdateNotes(notes: List<String>) {
    Surface(shape = MaterialTheme.shapes.medium, color = MaterialTheme.colorScheme.surfaceContainerHigh) {
        Column(Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("本次更新", Modifier.semantics { heading() }, style = MaterialTheme.typography.titleSmall)
            for (note in notes) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("•", Modifier.clearAndSetSemantics {}, color = MaterialTheme.colorScheme.primary)
                    Text(note, style = MaterialTheme.typography.bodyMedium)
                }
            }
        }
    }
}

@Composable
private fun UpdateDownloadProgress(state: UpdateState.Downloading) {
    val bytes by state.bytes.collectAsStateWithLifecycle()
    val total = state.release.sizeBytes
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(if (bytes >= total) "正在驗證更新檔與簽章…" else "正在下載更新…",
            Modifier.semantics { liveRegion = LiveRegionMode.Polite })
        LinearProgressIndicator(
            progress = { (bytes.toFloat() / total).coerceIn(0f, 1f) },
            modifier = Modifier.fillMaxWidth().semantics { contentDescription = "更新下載進度" },
        )
        Text("${byteLabel(bytes)} / ${byteLabel(total)}", style = MaterialTheme.typography.bodySmall)
    }
}
