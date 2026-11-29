package me.momonong.highlightcraft

import android.app.Activity
import android.app.Application
import android.content.ActivityNotFoundException
import android.content.Intent
import android.content.pm.PackageInstaller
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
    ) : UpdateState
}

internal enum class UpdateSystemAction { PREPARING, SETTINGS, INSTALLER }

internal class UpdateViewModel(
    application: Application,
    private val readRelease: suspend () -> UpdateRelease?,
) : AndroidViewModel(application) {
    constructor(application: Application) : this(application, UpdateClient(application.packageName)::check)

    private val installer = UpdateInstaller(application)
    private val cache = UpdatePackageStore(application.cacheDir, installer::verify)
    private val packageName = application.packageName
    private val state = MutableStateFlow<UpdateState>(UpdateState.Idle)
    val status = state.asStateFlow()

    init {
        viewModelScope.launch(Dispatchers.IO) { cache.removeExpired() }
    }

    fun check() = work(UpdateState.Checking) {
        val release = readRelease()
        when {
            release == null -> UpdateState.Unpublished
            release.versionCode <= BuildConfig.VERSION_CODE -> UpdateState.Current
            else -> UpdateState.Available(release)
        }
    }

    fun download(release: UpdateRelease) = work(UpdateState.Downloading(release)) {
        val allowed = installer.canInstall()
        UpdateState.Ready(UpdateClient(packageName).download(release, cache), allowed)
    }

    private fun work(busy: UpdateState, block: suspend () -> UpdateState) {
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
        }
    }

    fun requestInstallation(launch: (Intent) -> Unit) {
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
                )
                launch(intent)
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

    fun onSystemReturn(resultCode: Int, result: Intent?) {
        val ready = state.value as? UpdateState.Ready ?: return
        val allowed = installer.canInstall()
        val notice = when (ready.pending) {
            UpdateSystemAction.SETTINGS -> if (allowed) null else "尚未允許此來源安裝 App。"
            UpdateSystemAction.INSTALLER -> installationNotice(resultCode, result)
            else -> return
        }
        if (ready.pending == UpdateSystemAction.INSTALLER && notice == null) {
            ready.apk.file.delete()
            state.value = UpdateState.Installed
        } else {
            state.value = ready.copy(allowed = allowed, pending = null, notice = notice)
        }
    }

    override fun onCleared() {
        val ready = state.value as? UpdateState.Ready ?: return
        if (ready.pending != UpdateSystemAction.INSTALLER) ready.apk.file.delete()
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
    val state by updater.status.collectAsStateWithLifecycle()
    var open by rememberSaveable { mutableStateOf(false) }
    val system = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) {
        updater.onSystemReturn(it.resultCode, it.data)
    }
    TextButton(onClick = {
        open = true
        if (state !is UpdateState.Ready && state !is UpdateState.Available) updater.check()
    }, modifier = Modifier.semantics { if (compact) contentDescription = "應用程式更新" }) {
        Text(if (compact) "更新" else "應用程式更新")
    }
    if (!open) return
    val close = { open = false }
    val current = state
    val message = when (current) {
        UpdateState.Idle, UpdateState.Checking -> "正在檢查官方更新…"
        UpdateState.Unpublished -> "官方更新尚未提供。"
        UpdateState.Current -> "目前已是最新發布版本。"
        UpdateState.Installed -> "Android 已完成安裝。"
        is UpdateState.Available -> "新版 ${current.release.versionName} 可下載（${byteLabel(current.release.sizeBytes)}）。"
        is UpdateState.Downloading -> "正在下載並驗證 ${current.release.versionName}…"
        is UpdateState.Failed -> current.message
        is UpdateState.Ready -> current.notice ?: when {
            current.pending == UpdateSystemAction.PREPARING -> "正在核對安裝檔與簽章…"
            current.allowed -> "已驗證版本 ${current.apk.release.versionName}，安裝時請在 Android 確認。"
            else -> "已驗證版本 ${current.apk.release.versionName}。首次安裝需允許 HighlightCraft 安裝更新。"
        }
    }
    AlertDialog(onDismissRequest = close, title = { Text("版本更新") }, text = {
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text("目前版本 ${BuildConfig.VERSION_NAME}", style = MaterialTheme.typography.titleMedium)
            Text(message, Modifier.semantics { liveRegion = LiveRegionMode.Polite })
            if (current == UpdateState.Checking || current is UpdateState.Downloading ||
                current is UpdateState.Ready && current.pending == UpdateSystemAction.PREPARING
            ) LinearProgressIndicator(Modifier.fillMaxWidth())
        }
    }, confirmButton = {
        when (current) {
            is UpdateState.Available -> Button(onClick = { updater.download(current.release) }) { Text("下載更新") }
            is UpdateState.Failed -> Button(onClick = updater::check) { Text("重試") }
            is UpdateState.Ready -> Button(onClick = { updater.requestInstallation { system.launch(it) } },
                enabled = current.pending == null) { Text(if (current.allowed) "安裝更新" else "允許安裝") }
            else -> Unit
        }
    }, dismissButton = { TextButton(onClick = close) { Text("關閉") } })
}
