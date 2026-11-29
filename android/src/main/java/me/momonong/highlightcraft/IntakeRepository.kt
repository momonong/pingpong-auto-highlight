package me.momonong.highlightcraft

import android.content.ContentResolver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Process
import android.provider.OpenableColumns
import android.system.ErrnoException
import android.system.OsConstants
import java.io.IOException
import java.util.Locale
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.runInterruptible
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

class IntakeRepository(context: Context) {
    private val app = context.applicationContext
    private val store = IntakeStore(app.noBackupFilesDir.resolve("intake"))

    @Suppress("DEPRECATION")
    private val ownAuthorities by lazy {
        app.packageManager.getPackageInfo(app.packageName, PackageManager.GET_PROVIDERS).providers.orEmpty()
            .flatMap { it.authority.orEmpty().split(';') }
            .toSet()
    }

    /** The provider is read on IO and only when this ID does not already have a snapshot. */
    suspend fun add(
        uri: Uri,
        id: String = IntakeIntents.newRequestId(),
        ownerKey: String? = null,
        onProgress: (copiedBytes: Long, totalBytes: Long?) -> Unit = { _, _ -> },
    ): IntakeDraft = withContext(Dispatchers.IO) {
        val coroutine = currentCoroutineContext()
        intakeLock.withLock {
            runInterruptible {
                try {
                    store.add(id, { open(uri) }, ownerKey, coroutine::ensureActive, onProgress)
                } catch (error: SecurityException) {
                    throw IntakeException(IntakeFailure.ACCESS_DENIED, error)
                } catch (error: IOException) {
                    if (error is IntakeException) throw error
                    val noSpace = generateSequence<Throwable>(error) { it.cause }
                        .any { it is ErrnoException && it.errno == OsConstants.ENOSPC }
                    val reason = if (noSpace) IntakeFailure.INSUFFICIENT_SPACE else IntakeFailure.IO
                    throw IntakeException(reason, error)
                }
            }
        }
    }

    /** If an enqueue was interrupted, read the owner's durable queue IDs under the intake lock. */
    suspend fun restore(
        ownerKey: String? = null,
        queuedIds: (() -> Set<String>)? = null,
    ): List<IntakeDraft> = withContext(Dispatchers.IO) {
        intakeLock.withLock {
            if (queuedIds != null) store.reconcileHandoffs(ownerKey, queuedIds)
            store.restore(ownerKey)
        }
    }

    /** Call after successful sign-in, before restoring drafts for that account. */
    suspend fun claimUnassigned(ownerKey: String) = withContext(Dispatchers.IO) {
        intakeLock.withLock { store.claimUnassigned(ownerKey) }
    }

    suspend fun delete(id: String, ownerKey: String? = null): Boolean = withContext(Dispatchers.IO) {
        intakeLock.withLock { store.delete(id, ownerKey) }
    }

    /**
     * Enqueue must persist a transfer using the draft ID idempotently. Start the transfer after this
     * returns true. A process death while enqueueing is reconciled against the durable queue on restore.
     */
    suspend fun handoff(
        id: String,
        ownerKey: String? = null,
        enqueue: suspend (IntakeDraft) -> Unit,
    ): Boolean = withContext(Dispatchers.IO) {
        intakeLock.withLock {
            val draft = store.readyDraft(id, ownerKey) ?: return@withLock false
            withContext(NonCancellable) {
                store.prepareHandoff(id)
                enqueue(draft)
                store.markHandedOff(id)
            }
            true
        }
    }

    /** A successful or finally discarded transfer can release bytes while preserving replay protection. */
    suspend fun releaseHandedOff(id: String, requiredOwner: String? = null): Boolean =
        withContext(Dispatchers.IO) {
            intakeLock.withLock { store.releaseHandedOff(id, requiredOwner) }
        }

    private fun open(uri: Uri): IntakeInput {
        val authority = uri.encodedAuthority.orEmpty()
        if (uri.scheme != ContentResolver.SCHEME_CONTENT || !authority.matches(authorityPattern) ||
            authority in ownAuthorities ||
            app.packageManager.resolveContentProvider(authority, 0)?.applicationInfo?.uid == Process.myUid()
        ) {
            throw IntakeException(IntakeFailure.INVALID_SOURCE)
        }
        // This API checks an explicit URI grant. App-wide permissions for a provider are insufficient.
        if (app.checkUriPermission(uri, Process.myPid(), Process.myUid(), Intent.FLAG_GRANT_READ_URI_PERMISSION) !=
            PackageManager.PERMISSION_GRANTED
        ) {
            throw IntakeException(IntakeFailure.ACCESS_DENIED)
        }

        val resolver = app.contentResolver
        var displayName: String? = null
        var declaredSize: Long? = null
        val columns = arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE)
        resolver.query(uri, columns, null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) {
                val nameIndex = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (nameIndex >= 0 && !cursor.isNull(nameIndex)) displayName = cursor.getString(nameIndex)
                val sizeIndex = cursor.getColumnIndex(OpenableColumns.SIZE)
                if (sizeIndex >= 0 && !cursor.isNull(sizeIndex)) declaredSize = cursor.getLong(sizeIndex).takeIf { it > 0L }
            }
        }
        val name = displayName.orEmpty().substringAfterLast('/').substringAfterLast('\\')
            .replace(controlCharacters, "").trim().ifEmpty { "video" }
        val suffix = name.substringAfterLast('.', "").lowercase(Locale.ROOT)
        val declaredType = resolver.getType(uri)?.substringBefore(';')?.trim()?.lowercase(Locale.ROOT)
        val mimeType = when {
            declaredType != null && declaredType.matches(videoTypePattern) -> declaredType
            declaredType.isNullOrEmpty() || declaredType == "application/octet-stream" -> mimeBySuffix[suffix]
            else -> null
        } ?: throw IntakeException(IntakeFailure.UNSUPPORTED_VIDEO)

        val safeName = if (name.length <= 160) name else name.take(143) + name.takeLast(17)
        return IntakeInput(safeName, mimeType, declaredSize) {
            resolver.openInputStream(uri) ?: throw IntakeException(IntakeFailure.ACCESS_DENIED)
        }
    }

    private companion object {
        val intakeLock = Mutex()
        val authorityPattern = Regex("[A-Za-z0-9][A-Za-z0-9._-]*")
        val videoTypePattern = Regex("video/[a-z0-9][a-z0-9.+_-]{0,60}")
        val controlCharacters = Regex("[\\p{Cc}\\p{Cf}]")
        val mimeBySuffix = mapOf(
            "mp4" to "video/mp4",
            "mov" to "video/quicktime",
            "m4v" to "video/x-m4v",
            "mkv" to "video/x-matroska",
            "avi" to "video/x-msvideo",
            "webm" to "video/webm",
            "hevc" to "video/hevc",
        )
    }
}
