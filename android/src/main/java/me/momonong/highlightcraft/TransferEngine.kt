package me.momonong.highlightcraft

import java.io.File
import java.io.IOException
import java.io.RandomAccessFile

enum class TransferStatus {
    READY, RUNNING, PAUSED, FAILED, CREATE_UNCERTAIN, COMPLETED,
    DISCARD_PENDING, DISCARDED,
}

@ConsistentCopyVisibility
data class TransferItem internal constructor(
    val id: String,
    internal val base: String,
    internal val userId: String,
    val filename: String,
    internal val mimeType: String,
    val size: Long,
    internal val sourceModifiedAt: Long? = null,
    internal val uploadId: String? = null,
    val offset: Long = 0,
    val status: TransferStatus = TransferStatus.READY,
    val jobId: String? = null,
    val error: String? = null,
    internal val cloudCheckpoint: PCloudUploadCheckpoint? = null,
    internal val cloudFileId: Long? = null,
    internal val cloudFolderUrl: String? = null,
    val storedName: String? = null,
) {
    val canStart: Boolean
        get() = status == TransferStatus.READY ||
            status == TransferStatus.PAUSED ||
            status == TransferStatus.FAILED
}

internal data class TransferOffset(val length: Long, val offset: Long)
internal data class TransferPatch(val offset: Long, val jobId: String?)
internal class TransferCreateRejected(message: String, cause: Throwable) : IOException(message, cause)

// TUS needs the checksum before the body. Read the same range twice with a small,
// reusable buffer so the workspace's chunk size never becomes a heap allocation.
internal class UploadChunk(
    private val input: RandomAccessFile,
    val offset: Long,
    val length: Long,
    private val buffer: ByteArray,
) {
    fun read(consume: (ByteArray, Int) -> Unit) {
        input.seek(offset)
        var remaining = length
        while (remaining > 0) {
            val count = minOf(buffer.size.toLong(), remaining).toInt()
            input.readFully(buffer, 0, count)
            consume(buffer, count)
            remaining -= count
        }
    }
}

internal interface TransferEndpoint {
    fun chunkSize(size: Long): Long
    fun create(item: TransferItem): String
    fun inspect(id: String): TransferOffset
    fun patch(id: String, chunk: UploadChunk): TransferPatch
    fun completedJob(id: String, size: Long): String
}

internal class TransferEngine(private val endpoint: TransferEndpoint) {
    fun run(
        initial: TransferItem,
        source: File,
        ensureActive: () -> Unit = {},
        checkpoint: (TransferItem) -> Unit,
    ) {
        if (!initial.canStart) throw IOException("這筆上傳目前無法繼續。")

        var item = initial.copy(status = TransferStatus.RUNNING, error = null)
        checkpoint(item)
        ensureActive()

        val uploadId: String
        if (item.uploadId == null) {
            validateSource(source, item)
            val chunkSize = endpoint.chunkSize(item.size)
            ensureActive()
            // The backend has no idempotency key. Persist the ambiguous state before POST.
            checkpoint(item.copy(status = TransferStatus.CREATE_UNCERTAIN))
            uploadId = try {
                endpoint.create(item)
            } catch (error: TransferCreateRejected) {
                checkpoint(item)
                throw error
            }
            item = item.copy(uploadId = uploadId)
            checkpoint(item)
            item = sendRemaining(item, source, uploadId, chunkSize, ensureActive, checkpoint)
        } else {
            uploadId = checkNotNull(item.uploadId)
            val offset = serverOffset(uploadId, item.size)
            item = item.copy(offset = offset)
            checkpoint(item)
            if (offset < item.size) {
                validateSource(source, item)
                ensureActive()
                val chunkSize = endpoint.chunkSize(item.size)
                item = sendRemaining(item, source, uploadId, chunkSize, ensureActive, checkpoint)
            }
        }

        ensureActive()
        val jobId = item.jobId ?: endpoint.completedJob(uploadId, item.size)
        checkpoint(item.copy(status = TransferStatus.COMPLETED, jobId = jobId, error = null))
    }

    private fun validateSource(source: File, item: TransferItem) {
        if (!source.isFile || source.length() != item.size ||
            (item.sourceModifiedAt != null && source.lastModified() != item.sourceModifiedAt)
        ) {
            throw IOException("手機上的暫存影片已變更或遺失，無法繼續這筆上傳。")
        }
    }

    private fun serverOffset(id: String, size: Long): Long {
        val inspection = endpoint.inspect(id)
        if (inspection.length != size || inspection.offset !in 0..size) {
            throw IOException("伺服器回報的影片長度或上傳進度與這筆上傳不符。")
        }
        return inspection.offset
    }

    private fun sendRemaining(
        initial: TransferItem,
        source: File,
        uploadId: String,
        chunkSize: Long,
        ensureActive: () -> Unit,
        checkpoint: (TransferItem) -> Unit,
    ): TransferItem {
        require(chunkSize > 0)
        var item = initial
        RandomAccessFile(source, "r").use { input ->
            val buffer = ByteArray(64 * 1024)
            while (item.offset < item.size) {
                ensureActive()
                val chunk = UploadChunk(input, item.offset, minOf(chunkSize, item.size - item.offset), buffer)
                val expectedOffset = item.offset + chunk.length
                val patch = try {
                    endpoint.patch(uploadId, chunk).also {
                        if (it.offset != expectedOffset ||
                            (it.jobId != null && it.offset != item.size)
                        ) throw IOException("伺服器回報的上傳進度無效。")
                    }
                } catch (error: IOException) {
                    ensureActive()
                    val recoveredOffset = try {
                        serverOffset(uploadId, item.size)
                    } catch (inspectError: IOException) {
                        error.addSuppressed(inspectError)
                        throw error
                    }
                    // The server commits one full PATCH at a time. A lost response may leave the
                    // offset at the start or end of this chunk. Any other advance needs review.
                    if (recoveredOffset != expectedOffset) throw error
                    TransferPatch(recoveredOffset, null)
                }
                item = item.copy(offset = patch.offset, jobId = patch.jobId)
                checkpoint(item)
            }
        }
        return item
    }
}
