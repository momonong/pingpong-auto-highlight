package me.momonong.highlightcraft

import android.app.Application
import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.provider.DocumentsContract
import android.util.AtomicFile
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import java.io.DataInputStream
import java.io.File
import java.io.FileNotFoundException
import java.io.IOException
import java.util.UUID
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.json.JSONObject

internal class HighlightDocumentSaver(activity: ComponentActivity, studio: StudioModel) {
    private val coordinator = ViewModelProvider(activity, viewModelFactory {
        initializer { SaveCoordinator(activity.application, studio) }
    })[SaveCoordinator::class]

    private val picker = activity.activityResultRegistry.register(
        "highlightDocumentSaver", activity, object : ActivityResultContracts.CreateDocument("video/mp4") {
            override fun createIntent(context: Context, input: String): Intent =
                super.createIntent(context, input).addCategory(Intent.CATEGORY_OPENABLE)
                    .putExtra(DocumentsContract.EXTRA_INITIAL_URI,
                        DocumentsContract.buildRootUri("com.android.providers.downloads.documents", "downloads"))
        }, coordinator::receive,
    )

    fun restore(savedInstanceState: Bundle?) = coordinator.restore(savedInstanceState)

    fun saveState(outState: Bundle) = coordinator.saveState(outState)

    fun launch(file: File, displayName: String, session: CraftSession) {
        coordinator.prepare(file, session)
        try {
            picker.launch(displayName)
        } catch (error: Exception) {
            coordinator.launchFailed()
            if (error is ActivityNotFoundException) throw SaveFailure("這支手機無法開啟系統儲存視窗。", error)
            throw error
        }
    }

    private data class Pending(val id: String, val workspace: String, val userId: String)

    private data class Receipt(val request: Pending, val uri: Uri, val length: Long, val managedGrant: Boolean)

    private class SaveCoordinator(private val app: Application, private val studio: StudioModel) : ViewModel() {
        private val journal = AtomicFile(File(app.noBackupFilesDir, "highlight-document-export"))
        private var restored = false
        private var pending: Pending? = null
        private var copying = false
        private var recovery: Job? = null
        private var recoveredId: String? = null

        fun restore(saved: Bundle?) {
            if (restored) return
            restored = true
            pending = saved?.let(::restoreRequest)
            if (journal.baseFile.exists()) recovery = viewModelScope.launch { recover() }
        }

        private fun restoreRequest(saved: Bundle): Pending? {
            val id = saved.getString(ID)?.takeIf(::isUuid) ?: return null
            val workspace = saved.getString(WORKSPACE)?.takeIf(String::isNotBlank) ?: return null
            val userId = saved.getString(USER)?.takeIf(API_ENTITY_ID::matches) ?: return null
            return Pending(id, workspace, userId)
        }

        fun saveState(state: Bundle) {
            val request = pending ?: return
            state.putString(ID, request.id)
            state.putString(WORKSPACE, request.workspace)
            state.putString(USER, request.userId)
        }

        fun prepare(file: File, session: CraftSession) {
            check(pending == null && !copying) { "已有精華正在儲存，請先完成目前的操作。" }
            check(recovery?.isActive != true) { "正在確認上次的儲存結果，請稍候。" }
            val id = file.parentFile?.name
            require(id != null && isUuid(id)) { "影片暫存位置無效，請重新下載。" }
            val request = Pending(id, session.base, session.userId)
            checkOwner(request)
            val source = source(request)
            check(file.canonicalFile == source && source.isFile && source.length() > 0) {
                "影片暫存已失效，請重新下載。"
            }
            pending = request
        }

        fun launchFailed() { pending = null }

        fun receive(uri: Uri?) {
            val request = pending ?: return
            pending = null
            if (uri == null) {
                viewModelScope.launch {
                    recovery?.join()
                    if (request.id != recoveredId) {
                        withContext(NonCancellable + Dispatchers.IO) { discard(request) }
                    }
                }
                return
            }
            copying = true
            viewModelScope.launch {
                var errorMessage: String? = null
                try {
                    recovery?.join()
                    if (request.id == recoveredId) return@launch
                    studio.screen.first { it.initialized }
                    withContext(Dispatchers.IO) { exportLock.withLock { copy(request, uri) } }
                } catch (error: Exception) {
                    if (error is CancellationException) throw error
                    errorMessage = (error as? SaveFailure)?.message ?: "無法儲存影片，請確認儲存位置後重試。"
                } finally {
                    if (request.id != recoveredId) withContext(NonCancellable + Dispatchers.IO) { discard(request) }
                    copying = false
                }
                if (errorMessage != null) studio.notifyError(errorMessage)
                else if (owns(request)) studio.highlightSaved()
            }
        }

        private suspend fun recover() {
            studio.screen.first { it.initialized }
            try {
                val receipt = withContext(Dispatchers.IO) { exportLock.withLock { readReceipt() } } ?: return
                recoveredId = receipt.request.id
                if (pending?.id == recoveredId) pending = null
                val complete = withContext(Dispatchers.IO) {
                    exportLock.withLock {
                        if (readReceipt() != receipt || !matchesSource(receipt)) return@withLock false
                        clearReceipt(receipt)
                        discard(receipt.request)
                        true
                    }
                }
                if (complete) {
                    if (owns(receipt.request)) studio.highlightSaved()
                    return
                }
            } catch (error: Exception) {
                if (error is CancellationException) throw error
            }
            // SAF offers no atomic check-and-replace. Incomplete or changed external files are left untouched.
            studio.notifyError("上次儲存中斷，無法確認影片完整。請檢查儲存位置，再重新下載精華。")
        }

        private suspend fun matchesSource(receipt: Receipt): Boolean {
            if (!owns(receipt.request) || !hasPersistedRead(receipt.uri) ||
                !DocumentsContract.isDocumentUri(app, receipt.uri)
            ) return false
            val file = source(receipt.request)
            if (!file.isFile || file.length() != receipt.length) return false
            val coroutine = currentCoroutineContext()
            return DataInputStream(file.inputStream()).use { expected ->
                val document = app.contentResolver.openInputStream(receipt.uri) ?: return false
                DataInputStream(document).use { actual ->
                    val left = ByteArray(BUFFER_SIZE)
                    val right = ByteArray(BUFFER_SIZE)
                    var remaining = receipt.length
                    while (remaining > 0) {
                        coroutine.ensureActive()
                        checkOwner(receipt.request)
                        val size = minOf(remaining, BUFFER_SIZE.toLong()).toInt()
                        expected.readFully(left, 0, size)
                        actual.readFully(right, 0, size)
                        for (index in 0 until size) if (left[index] != right[index]) return false
                        remaining -= size
                    }
                    expected.read() == -1 && actual.read() == -1 && owns(receipt.request)
                }
            }
        }

        private fun readReceipt(): Receipt? = try {
            val data = JSONObject(journal.readFully().decodeToString())
            val id = data.getString(ID)
            val workspace = data.getString(WORKSPACE)
            val userId = data.getString(USER)
            val length = data.getLong("length")
            require(isUuid(id) && workspace.isNotBlank() && API_ENTITY_ID.matches(userId) && length > 0)
            Receipt(Pending(id, workspace, userId), Uri.parse(data.getString("uri")), length, data.getBoolean("managedGrant"))
        } catch (_: FileNotFoundException) {
            null
        }

        private fun hasPersistedRead(uri: Uri): Boolean = app.contentResolver.persistedUriPermissions.any {
            it.uri == uri && it.isReadPermission
        }

        private fun recordReceipt(request: Pending, uri: Uri, length: Long): Receipt {
            runCatching { readReceipt() }.getOrNull()?.let(::releaseGrant)
            val receipt = Receipt(request, uri, length, !hasPersistedRead(uri))
            val data = JSONObject().put(ID, request.id).put(WORKSPACE, request.workspace).put(USER, request.userId)
                .put("uri", uri.toString()).put("length", length).put("managedGrant", receipt.managedGrant)
            // Persist the marker before asking Android to persist the grant or touching the output.
            journal.writeDurably(data.toString().encodeToByteArray())
            if (receipt.managedGrant) {
                try {
                    app.contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
                } catch (_: SecurityException) {
                    // Some providers grant access only for the foreground save.
                }
            }
            return receipt
        }

        private fun releaseGrant(receipt: Receipt) {
            if (!receipt.managedGrant || !hasPersistedRead(receipt.uri)) return
            try {
                app.contentResolver.releasePersistableUriPermission(receipt.uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            } catch (_: SecurityException) {
                // The grant can be revoked by the user or provider while the app is running.
            }
        }

        private fun clearReceipt(receipt: Receipt) {
            releaseGrant(receipt)
            journal.delete()
        }

        private fun owns(request: Pending): Boolean {
            val state = studio.screen.value
            val session = state.workspaceSession ?: return false
            return !state.connecting && session.expiresAt > System.currentTimeMillis() &&
                session.owns(request.workspace, request.userId)
        }

        private fun checkOwner(request: Pending) {
            if (!owns(request)) throw SaveFailure("登入已切換或過期，請重新下載精華。")
        }

        private fun source(request: Pending): File {
            val root = File(app.cacheDir.canonicalFile, "shared-highlights")
            val file = File(root, "${request.id}/highlight.mp4")
            if (file.canonicalFile != file) throw SaveFailure("影片暫存位置無效，請重新下載。")
            return file
        }

        private fun discard(request: Pending) {
            try {
                val file = source(request)
                file.delete()
                file.parentFile?.delete()
            } catch (_: IOException) {
                // Cache maintenance can reclaim files that could not be removed here.
            }
        }

        private suspend fun copy(request: Pending, uri: Uri) {
            checkOwner(request)
            if (!DocumentsContract.isDocumentUri(app, uri)) {
                throw SaveFailure("系統未回傳可儲存的文件，請重新選擇位置。")
            }
            val resolver = app.contentResolver
            val coroutine = currentCoroutineContext()
            var startedWriting = false
            var receipt: Receipt? = null
            try {
                val file = source(request)
                if (!file.isFile || file.length() <= 0) throw SaveFailure("影片暫存已失效，請重新下載。")
                file.inputStream().use { input ->
                    var remaining = input.channel.size()
                    if (remaining <= 0) throw IOException("Prepared document changed")
                    val existing = resolver.openInputStream(uri) ?: throw IOException("Unavailable document")
                    existing.use {
                        if (it.read() != -1) throw SaveFailure("儲存位置已有內容，請使用其他檔名。")
                    }
                    coroutine.ensureActive()
                    checkOwner(request)
                    receipt = recordReceipt(request, uri, remaining)
                    coroutine.ensureActive()
                    checkOwner(request)
                    val output = resolver.openOutputStream(uri, "w") ?: throw IOException("Unavailable document")
                    output.use {
                        val buffer = ByteArray(BUFFER_SIZE)
                        while (true) {
                            val count = input.read(buffer)
                            if (count < 0) break
                            coroutine.ensureActive()
                            checkOwner(request)
                            if (count > remaining) throw IOException("Prepared document changed")
                            startedWriting = true
                            it.write(buffer, 0, count)
                            remaining -= count
                        }
                        if (!startedWriting || remaining != 0L) throw IOException("Incomplete prepared document")
                    }
                }
                coroutine.ensureActive()
                checkOwner(request)
            } catch (error: Exception) {
                // The picker creates a fresh document. Roll back only after trying to write bytes to it.
                val cleaned = !startedWriting || try {
                    DocumentsContract.deleteDocument(resolver, uri)
                } catch (_: Exception) {
                    false
                }
                if (cleaned) receipt?.let(::clearReceipt)
                if (error is CancellationException) throw error
                if (!cleaned) throw SaveFailure("儲存失敗，儲存位置可能留下不完整的影片。", error)
                throw error
            }
            receipt?.let(::clearReceipt)
        }
    }

    private class SaveFailure(message: String, cause: Throwable? = null) : IOException(message, cause)

    private companion object {
        const val ID = "highlightDocumentSaver.id"
        const val WORKSPACE = "highlightDocumentSaver.workspace"
        const val USER = "highlightDocumentSaver.user"
        const val BUFFER_SIZE = 64 * 1024
        val exportLock = Mutex()

        fun isUuid(value: String): Boolean = try {
            UUID.fromString(value).toString() == value
        } catch (_: IllegalArgumentException) {
            false
        }
    }
}
