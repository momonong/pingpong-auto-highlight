package me.momonong.highlightcraft

import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.util.UUID

/** A complete private snapshot. The file is read-only to callers. */
data class IntakeDraft(
    val id: String,
    val displayName: String,
    val sizeBytes: Long,
    val mimeType: String,
    val file: File,
)

enum class IntakeFailure {
    INVALID_SOURCE,
    ACCESS_DENIED,
    UNSUPPORTED_VIDEO,
    EMPTY_VIDEO,
    INCOMPLETE_COPY,
    INSUFFICIENT_SPACE,
    ALREADY_HANDED_OFF,
    DISCARDED,
    NOT_OWNER,
    IO,
}

class IntakeException(val reason: IntakeFailure, cause: Throwable? = null) : IOException(
    when (reason) {
        IntakeFailure.INVALID_SOURCE -> "請從相簿或檔案選擇影片。"
        IntakeFailure.ACCESS_DENIED -> "無法讀取影片，請重新選擇或分享。"
        IntakeFailure.UNSUPPORTED_VIDEO -> "影片來源的格式不受支援。"
        IntakeFailure.EMPTY_VIDEO -> "影片檔案是空的。"
        IntakeFailure.INCOMPLETE_COPY -> "影片讀取中斷，請重新選擇或分享。"
        IntakeFailure.INSUFFICIENT_SPACE -> "裝置空間不足，無法暫存影片。"
        IntakeFailure.ALREADY_HANDED_OFF -> "這支影片已交給上傳。"
        IntakeFailure.DISCARDED -> "這筆影片草稿已移除。"
        IntakeFailure.NOT_OWNER -> "這筆影片草稿屬於其他帳號。"
        IntakeFailure.IO -> "無法存取暫存影片，請再試一次。"
    },
    cause,
)

internal data class IntakeInput(
    val displayName: String,
    val mimeType: String,
    val reportedSizeBytes: Long?,
    val open: () -> InputStream,
)

// IntakeRepository serializes operations in the application process, including cleanup and handoff.
internal class IntakeStore(private val root: File) {
    fun add(
        id: String,
        source: () -> IntakeInput,
        ownerKey: String? = null,
        checkActive: () -> Unit = {},
        onProgress: (Long, Long?) -> Unit = { _, _ -> },
    ): IntakeDraft {
        val directory = directory(id)
        if (directory.resolve(HANDED_OFF).isFile) throw IntakeException(IntakeFailure.ALREADY_HANDED_OFF)
        if (directory.resolve(DISCARDED).isFile) throw IntakeException(IntakeFailure.DISCARDED)
        if (activeMetadata(directory).isFile && owner(directory) != ownerKey) {
            throw IntakeException(IntakeFailure.NOT_OWNER)
        }
        readyDraft(id, ownerKey)?.let { return it }

        if (directory.exists() && !directory.deleteRecursively()) throw IntakeException(IntakeFailure.IO)
        checkActive()
        val input = source()
        if ((!root.isDirectory && !root.mkdirs()) || !directory.mkdir()) throw IntakeException(IntakeFailure.IO)

        val file = directory.resolve(SOURCE)
        val part = directory.resolve("source.part")
        val pendingMetadata = directory.resolve("draft.part")
        val committedMetadata = directory.resolve(DRAFT)
        try {
            val expectedSize = input.reportedSizeBytes
            requireSpace(expectedSize ?: 1L)
            val size = copy(input, part, checkActive, onProgress)
            if (size == 0L) throw IntakeException(IntakeFailure.EMPTY_VIDEO)
            if (expectedSize != null && size != expectedSize) throw IntakeException(IntakeFailure.INCOMPLETE_COPY)
            move(part, file)
            if (ownerKey != null) writeOwner(directory, ownerKey)
            FileOutputStream(pendingMetadata).use { output ->
                DataOutputStream(output).use { metadata ->
                    metadata.writeUTF(input.displayName)
                    metadata.writeUTF(input.mimeType)
                    metadata.writeLong(size)
                    metadata.flush()
                    output.fd.sync()
                }
            }
            checkActive()
            move(pendingMetadata, committedMetadata)
            return IntakeDraft(id, input.displayName, size, input.mimeType, file)
        } finally {
            if (!committedMetadata.exists()) directory.deleteRecursively()
        }
    }

    private fun copy(
        source: IntakeInput,
        part: File,
        checkActive: () -> Unit,
        onProgress: (Long, Long?) -> Unit,
    ): Long {
        val buffer = ByteArray(1024 * 1024)
        var copied = 0L
        var lastProgress = System.nanoTime()
        source.open().use { input ->
            FileOutputStream(part).use { output ->
                while (true) {
                    checkActive()
                    val count = input.read(buffer)
                    if (count < 0) break
                    if (count == 0) throw IntakeException(IntakeFailure.INCOMPLETE_COPY)
                    requireSpace(count.toLong())
                    output.write(buffer, 0, count)
                    copied += count
                    val now = System.nanoTime()
                    if (now - lastProgress >= 150_000_000L) {
                        onProgress(copied, source.reportedSizeBytes)
                        lastProgress = now
                    }
                }
                onProgress(copied, source.reportedSizeBytes)
                checkActive()
                output.fd.sync()
            }
        }
        return copied
    }

    fun restore(ownerKey: String? = null): List<IntakeDraft> = entries()
        .sortedByDescending { activeMetadata(it).lastModified() }
        .mapNotNull { directory ->
            when {
                directory.resolve(HANDED_OFF).isFile -> null
                directory.resolve(DISCARDED).isFile -> {
                    directory.resolve(SOURCE).delete()
                    null
                }
                activeMetadata(directory).isFile -> readyDraft(directory.name, ownerKey)
                else -> {
                    directory.deleteRecursively()
                    null
                }
            }
        }

    fun readyDraft(id: String, ownerKey: String? = null): IntakeDraft? {
        val directory = directory(id)
        val metadata = activeMetadata(directory)
        if (!metadata.isFile || owner(directory) != ownerKey) return null
        return DataInputStream(metadata.inputStream()).use { input ->
            val name = input.readUTF()
            val mime = input.readUTF()
            val size = input.readLong()
            val file = directory.resolve(SOURCE)
            if (size <= 0L || !file.isFile || file.length() != size) {
                throw IntakeException(IntakeFailure.INCOMPLETE_COPY)
            }
            IntakeDraft(id, name, size, mime, file)
        }
    }

    fun claimUnassigned(ownerKey: String) {
        require(ownerKey.isNotBlank())
        for (directory in entries()) {
            if (directory.resolve(DRAFT).isFile && owner(directory) == null) writeOwner(directory, ownerKey)
        }
    }

    fun prepareHandoff(id: String) {
        val directory = directory(id)
        val pending = directory.resolve(HANDOFF_PENDING)
        if (!pending.isFile) move(directory.resolve(DRAFT), pending)
    }

    fun markHandedOff(id: String) {
        val directory = directory(id)
        move(directory.resolve(HANDOFF_PENDING), directory.resolve(HANDED_OFF))
    }

    fun reconcileHandoffs(ownerKey: String?, queuedIds: () -> Set<String>) {
        val entries = entries().filter { it.resolve(HANDOFF_PENDING).isFile && owner(it) == ownerKey }
        if (entries.isEmpty()) return
        val queued = queuedIds()
        for (directory in entries) {
            val result = if (directory.name in queued) HANDED_OFF else DRAFT
            move(directory.resolve(HANDOFF_PENDING), directory.resolve(result))
        }
    }

    fun delete(id: String, ownerKey: String? = null): Boolean {
        val directory = directory(id)
        val draft = directory.resolve(DRAFT)
        if (!draft.isFile || owner(directory) != ownerKey) return false
        move(draft, directory.resolve(DISCARDED))
        deleteSource(directory)
        return true
    }

    private fun owner(directory: File): String? {
        val file = directory.resolve(OWNER)
        if (!file.isFile) return null
        return DataInputStream(file.inputStream()).use { it.readUTF() }
    }

    private fun writeOwner(directory: File, ownerKey: String) {
        require(ownerKey.isNotBlank())
        val part = directory.resolve("owner.part")
        FileOutputStream(part).use { output ->
            DataOutputStream(output).use { metadata ->
                metadata.writeUTF(ownerKey)
                metadata.flush()
                output.fd.sync()
            }
        }
        move(part, directory.resolve(OWNER))
    }

    fun releaseHandedOff(id: String, requiredOwner: String? = null): Boolean {
        val directory = directory(id)
        if (requiredOwner != null && owner(directory) != requiredOwner) return false
        if (directory.resolve(HANDOFF_PENDING).isFile) markHandedOff(id)
        if (!directory.resolve(HANDED_OFF).isFile) return false
        deleteSource(directory)
        return true
    }

    private fun deleteSource(directory: File) {
        val file = directory.resolve(SOURCE)
        if (file.exists() && !file.delete()) throw IntakeException(IntakeFailure.IO)
    }

    // Import only into space that is already free; avoid evicting other apps' caches for a video.
    @Suppress("UsableSpace")
    private fun requireSpace(bytes: Long) {
        // Reserve space for metadata and avoid filling the app's storage volume with an unknown-size stream.
        if (root.usableSpace - MIN_FREE_BYTES < bytes) throw IntakeException(IntakeFailure.INSUFFICIENT_SPACE)
    }

    private fun directory(id: String): File {
        require(validId(id)) { "Invalid intake ID" }
        return root.resolve(id)
    }

    private fun entries(): List<File> = root.listFiles().orEmpty()
        .filter { it.isDirectory && validId(it.name) }

    private fun activeMetadata(directory: File): File = directory.resolve(HANDOFF_PENDING)
        .takeIf { it.isFile } ?: directory.resolve(DRAFT)

    private fun validId(id: String): Boolean =
        id.length == 36 && runCatching { UUID.fromString(id).toString() == id }.getOrDefault(false)

    private fun move(source: File, destination: File) {
        if (!source.renameTo(destination)) throw IntakeException(IntakeFailure.IO)
    }

    private companion object {
        const val SOURCE = "source"
        const val OWNER = "owner"
        const val DRAFT = "draft"
        const val HANDOFF_PENDING = "handoff-pending"
        const val HANDED_OFF = "handed-off"
        const val DISCARDED = "discarded"
        const val MIN_FREE_BYTES = 8L * 1024 * 1024
    }
}
