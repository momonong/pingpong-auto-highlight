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
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.TextButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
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
import kotlinx.coroutines.flow.MutableStateFlow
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
    data class Downloading(val release: UpdateRelease) : UpdateState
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
    private val readRelease: suspend () -> UpdateRelease?,
) : AndroidViewModel(application) {
    constructor(application: Application, savedState: SavedStateHandle) :
        this(application, savedState, UpdateClient(application.packageName)::check)

    constructor(application: Application, readRelease: suspend () -> UpdateRelease?) :
        this(application, SavedStateHandle(), readRelease)

    private val installer = UpdateInstaller(application)
    private val cache = UpdatePackageStore(application.cacheDir, installer::verify)
    private val packageName = application.packageName
    private val state = MutableStateFlow(restorePending())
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

    fun check() = work(UpdateState.Checking) {
        val release = readRelease()
        when {
            release == null -> UpdateState.Unpublished
            release.versionCode <= BuildConfig.VERSION_CODE -> UpdateState.Current
            else -> UpdateState.Available(release)
        }
    }

    fun download(release: UpdateRelease) = work(UpdateState.Downloading(release), onComplete = ::requestInstallation) {
        val apk = UpdateClient(packageName).download(release, cache)
        UpdateState.Ready(apk, installer.canInstall())
    }

    private fun work(busy: UpdateState, onComplete: () -> Unit = {}, block: suspend () -> UpdateState) {
        val current = state.value
        if (current == UpdateState.Checking || current is UpdateState.Downloading || current is UpdateState.Ready) return
        state.value = busy
        viewModelScope.launch {
            state.value = try {
                block()
            } catch (error: CancellationException) {
                throw error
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
internal fun UpdateSection(updater: UpdateViewModel = viewModel(), compact: Boolean = false) {
    var open by rememberSaveable { mutableStateOf(false) }
    UpdateTrigger(compact) { open = true; updater.openPrompt() }
    UpdatePrompt(updater, open) { open = false }
}

internal fun UpdateViewModel.openPrompt() {
    if (status.value !is UpdateState.Ready && status.value !is UpdateState.Available) check()
}

@Composable
internal fun UpdateTrigger(compact: Boolean, open: () -> Unit) {
    TextButton(onClick = open, modifier = Modifier.semantics {
        if (compact) contentDescription = "應用程式更新"
    }) { Text(if (compact) "更新" else "應用程式更新") }
}

@Composable
internal fun UpdatePrompt(updater: UpdateViewModel, open: Boolean, close: () -> Unit) {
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
    if (!open) return
    val state = current
    val installing = state is UpdateState.Downloading || state is UpdateState.Ready && state.pending != null
    val message = when (state) {
        UpdateState.Idle, UpdateState.Checking -> "正在檢查官方更新…"
        UpdateState.Unpublished -> "官方更新尚未提供。"
        UpdateState.Current -> "目前已是最新發布版本。"
        UpdateState.Installed -> "Android 已完成安裝。"
        is UpdateState.Available -> {
            val build = if (state.release.versionName == BuildConfig.VERSION_NAME) " · 版本代碼 ${state.release.versionCode}" else ""
            "新版 ${state.release.versionName}$build 可下載（${byteLabel(state.release.sizeBytes)}）。"
        }
        is UpdateState.Downloading -> "正在下載並驗證 ${state.release.versionName}…"
        is UpdateState.Failed -> state.message
        is UpdateState.Ready -> state.notice ?: when {
            state.pending == UpdateSystemAction.PREPARING -> "正在核對安裝檔與簽章…"
            state.allowed -> "已驗證版本 ${state.apk.release.versionName}，安裝時請在 Android 確認。"
            else -> "已驗證版本 ${state.apk.release.versionName}。首次安裝需允許 HighlightCraft 安裝更新。"
        }
    }
    AlertDialog(onDismissRequest = { if (!installing) close() }, title = { Text("版本更新") }, text = {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text("目前版本 ${BuildConfig.VERSION_NAME} · 版本代碼 ${BuildConfig.VERSION_CODE}",
                style = MaterialTheme.typography.titleMedium)
            Text(message, Modifier.semantics { liveRegion = LiveRegionMode.Polite })
            if (state == UpdateState.Checking || state is UpdateState.Downloading ||
                state is UpdateState.Ready && state.pending == UpdateSystemAction.PREPARING
            ) LinearProgressIndicator(Modifier.fillMaxWidth())
        }
    }, confirmButton = {
        when (state) {
            is UpdateState.Available -> Button(onClick = { updater.download(state.release) }) { Text("下載更新") }
            is UpdateState.Failed -> Button(onClick = updater::check) { Text("重試") }
            is UpdateState.Ready -> Button(onClick = { updater.requestInstallation() },
                enabled = state.pending == null) { Text(if (state.allowed) "安裝更新" else "允許安裝") }
            else -> Unit
        }
    }, dismissButton = { TextButton(onClick = close, enabled = !installing) { Text("關閉") } })
}
