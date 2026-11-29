package me.momonong.highlightcraft

import android.app.Activity
import android.app.Application
import android.content.ActivityNotFoundException
import android.content.Intent
import android.content.pm.PackageInstaller
import androidx.core.net.toUri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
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
    data object Unpublished : UpdateState
    data object Current : UpdateState
    data object Installed : UpdateState
    data class Available(val release: UpdateRelease) : UpdateState
    data class Downloading(val release: UpdateRelease) : UpdateState
    data class Failed(val message: String, val release: UpdateRelease? = null) : UpdateState
    data class Ready(
        val apk: VerifiedUpdate,
        val allowed: Boolean,
        val pending: UpdateSystemAction? = null,
        val notice: String? = null,
    ) : UpdateState
}

internal enum class UpdateSystemAction { PREPARING, SETTINGS, INSTALLER }

internal class UpdateViewModel(application: Application) : AndroidViewModel(application) {
    private val installer = UpdateInstaller(application)
    private val cache = UpdatePackageStore(application.cacheDir, installer::verify)
    private val packageName = application.packageName
    private val state = MutableStateFlow<UpdateState>(UpdateState.Idle)
    val status = state.asStateFlow()

    init {
        viewModelScope.launch(Dispatchers.IO) { cache.removeExpired() }
    }

    fun check(base: String) {
        work(UpdateState.Checking) {
            latest(UpdateClient(base, packageName).check())
        }
    }

    fun download(base: String, release: UpdateRelease) {
        val retry = state.value is UpdateState.Failed
        work(UpdateState.Downloading(release), release) {
            val client = UpdateClient(base, packageName)
            val result = latest(if (retry) client.check() else release)
            if (result is UpdateState.Available && result.release == release) {
                val allowed = installer.canInstall()
                UpdateState.Ready(client.download(release, cache), allowed)
            } else {
                result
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
                    state.value = UpdateState.Failed(error.message.orEmpty(), ready.apk.release)
                } else {
                    state.value = ready.copy(allowed = false, notice = "請先允許此來源安裝 App。")
                }
            } catch (_: IOException) {
                ready.apk.file.delete()
                state.value = UpdateState.Failed("無法讀取更新檔，請重新下載。", ready.apk.release)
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

    private fun latest(release: UpdateRelease?): UpdateState = when {
        release == null -> UpdateState.Unpublished
        release.versionCode <= BuildConfig.VERSION_CODE -> UpdateState.Current
        else -> UpdateState.Available(release)
    }

    private fun work(
        working: UpdateState,
        release: UpdateRelease? = null,
        run: suspend () -> UpdateState,
    ) {
        if (state.value is UpdateState.Checking || state.value is UpdateState.Downloading ||
            state.value is UpdateState.Ready
        ) return
        state.value = working
        viewModelScope.launch {
            state.value = try {
                run()
            } catch (error: CancellationException) {
                throw error
            } catch (error: UpdateFailure) {
                UpdateState.Failed(error.message.orEmpty(), release)
            } catch (_: IOException) {
                val message = if (release == null) "無法連上更新服務，請檢查網路後再試。"
                    else "無法完成下載，請檢查網路與儲存空間後再試。"
                UpdateState.Failed(message, release)
            } catch (_: Exception) {
                UpdateState.Failed("無法完成更新，請稍後重試。", release)
            }
        }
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
fun UpdateSection(base: String? = null) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("應用程式更新", style = MaterialTheme.typography.titleMedium)
        Text("目前版本 ${BuildConfig.VERSION_NAME}")
        if (BuildConfig.DRIVE_UPDATE_FILE_ID.isNotEmpty()) {
            DriveUpdateButton(BuildConfig.DRIVE_UPDATE_FILE_ID)
        }
        if (!base.isNullOrBlank()) WorkspaceUpdateSection(base)
    }
}

@Composable
private fun DriveUpdateButton(fileId: String) {
    val context = LocalContext.current
    var openFailed by rememberSaveable { mutableStateOf(false) }
    Button(
        onClick = {
            val uri = "https://drive.google.com/file/d/$fileId/view?usp=drivesdk".toUri()
            val intent = Intent(Intent.ACTION_VIEW, uri)
                .addCategory(Intent.CATEGORY_BROWSABLE)
            openFailed = try {
                context.startActivity(intent)
                false
            } catch (_: ActivityNotFoundException) {
                true
            } catch (_: SecurityException) {
                true
            }
        },
        modifier = Modifier.fillMaxWidth(),
    ) {
        Text("在 Google Drive 開啟更新")
    }
    if (openFailed) {
        Text(
            "無法開啟 Google Drive。請確認手機上有可開啟 HTTPS 網址的應用程式。",
            modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
            color = MaterialTheme.colorScheme.error,
            style = MaterialTheme.typography.bodySmall,
        )
    } else {
        Text(
            "使用有存取權的 Google 帳號開啟 Drive，下載 APK 後依 Android 指示安裝。",
            style = MaterialTheme.typography.bodySmall,
        )
    }
}

@Composable
private fun WorkspaceUpdateSection(base: String) {
    val updater: UpdateViewModel = viewModel(key = "highlightcraft-update:$base")
    val state by updater.status.collectAsStateWithLifecycle()
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) {
        updater.onSystemReturn(it.resultCode, it.data)
    }
    val current = state
    val release = when (current) {
        is UpdateState.Available -> current.release
        is UpdateState.Downloading -> current.release
        is UpdateState.Failed -> current.release
        is UpdateState.Ready -> current.apk.release
        else -> null
    }
    val message = when (current) {
        UpdateState.Idle, is UpdateState.Available -> null
        UpdateState.Checking -> "正在檢查更新…"
        UpdateState.Unpublished -> "工作區尚未提供更新。"
        UpdateState.Current -> "工作區目前沒有更高版本。"
        UpdateState.Installed -> "Android 已完成安裝。"
        is UpdateState.Downloading -> "正在下載並驗證更新…"
        is UpdateState.Failed -> current.message
        is UpdateState.Ready -> current.notice ?: when {
            current.pending == UpdateSystemAction.PREPARING -> "正在驗證安裝檔…"
            current.allowed -> "已驗證更新檔，安裝時由 Android 確認。"
            else -> "Android 需要允許此來源才能安裝更新。"
        }
    }
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        release?.let { Text("工作區提供的版本 ${it.versionName}") }
        message?.let { Text(it, Modifier.semantics { liveRegion = LiveRegionMode.Polite }) }
        when (current) {
            UpdateState.Checking, is UpdateState.Downloading -> LinearProgressIndicator(Modifier.fillMaxWidth())
            UpdateState.Installed -> Unit
            is UpdateState.Available -> Button(onClick = { updater.download(base, current.release) }) {
                Text("下載更新")
            }
            is UpdateState.Ready -> Button(
                onClick = { updater.requestInstallation { launcher.launch(it) } },
                enabled = current.pending == null,
            ) {
                Text(if (current.allowed) "安裝更新" else "前往設定")
            }
            is UpdateState.Failed -> {
                val retry = current.release
                Button(onClick = {
                    if (retry == null) updater.check(base) else updater.download(base, retry)
                }) {
                    Text(if (retry == null) "重新檢查" else "重新下載")
                }
            }
            else -> OutlinedButton(onClick = { updater.check(base) }) {
                Text(if (current == UpdateState.Idle) "檢查工作區更新" else "重新檢查工作區")
            }
        }
    }
}
