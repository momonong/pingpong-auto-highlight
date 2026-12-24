package me.momonong.highlightcraft

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.util.AtomicFile
import com.google.gson.Gson
import com.google.gson.JsonParseException
import java.io.File
import java.io.FileNotFoundException
import java.io.IOException
import java.util.UUID
import java.util.concurrent.CopyOnWriteArraySet
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext

class TransferStore(context: Context) {
    private val directory = File(context.noBackupFilesDir, "highlightcraft-transfers")
    private val intakeDirectory = File(context.noBackupFilesDir.canonicalFile, "intake")
    private val intake = IntakeRepository(context)

    fun list(session: CraftSession): List<TransferItem> = synchronized(lock) {
        recordsOwned(session).filter { it.status != TransferStatus.DISCARDED }
            .map { it.displayState() }
            .sortedWith(compareBy<TransferItem> { it.status == TransferStatus.COMPLETED }
                .thenByDescending { record(it.id).baseFile.lastModified() })
    }

    suspend fun discardLocal(session: CraftSession, id: String): Boolean = withContext(Dispatchers.IO) {
        synchronized(lock) {
            val item = readOwned(session, id) ?: return@withContext false
            if (item.status == TransferStatus.DISCARDED) return@withContext true
            if (TransferRuns.isRunning(id, item.base, item.userId)) return@withContext false
            if (item.status != TransferStatus.DISCARD_PENDING) {
                write(item.copy(status = TransferStatus.DISCARD_PENDING, error = null))
            }
        }
        finishLocalDiscard(session, id)
        true
    }

    suspend fun recoverLocalDiscards(session: CraftSession) = withContext(Dispatchers.IO) {
        val pending = synchronized(lock) {
            recordsOwned(session).filter { it.status == TransferStatus.DISCARD_PENDING }
        }
        for (item in pending) {
            try {
                finishLocalDiscard(session, item.id)
            } catch (_: IOException) {
                // Keep the item visible and pending so the owner can retry cleanup.
            }
        }
    }

    fun enqueue(
        session: CraftSession,
        file: File,
        filename: String,
        mimeType: String,
        sourceId: String,
    ): TransferItem = synchronized(lock) {
        require(isTransferId(sourceId)) { "暫存影片編號無效。" }
        val expected = source(sourceId)
        require(file.canonicalFile == expected) {
            "請先把影片匯入 HighlightCraft 的暫存空間。"
        }
        val existing = read(sourceId)
        if (existing != null) {
            require(session.owns(existing.base, existing.userId)) {
                "這筆暫存影片已交接給另一個工作區或帳號。"
            }
            require(existing.status !in discardedStates) { "這筆影片在手機上的上傳記錄已移除。" }
            return@synchronized existing.displayState()
        }
        require(expected.isFile && expected.length() > 0) { "暫存影片遺失或是空檔。" }
        val item = TransferItem(
            id = sourceId,
            base = session.base,
            userId = session.userId,
            filename = filename,
            mimeType = mimeType.ifBlank { "application/octet-stream" },
            size = expected.length(),
            sourceModifiedAt = expected.lastModified(),
        )
        write(item)
        item
    }

    fun observe(onChange: () -> Unit): AutoCloseable {
        observers.add(onChange)
        return AutoCloseable { observers.remove(onChange) }
    }

    internal fun reserveRun(session: CraftSession, id: String): TransferRun? = synchronized(lock) {
        val item = readOwned(session, id) ?: throw IOException("找不到這筆上傳。")
        if (!item.displayState().canStart) return@synchronized null
        TransferRun(id, session).takeIf(TransferRuns::reserve)
    }

    internal fun findCheckpoint(session: CraftSession, id: String): TransferItem? = synchronized(lock) {
        readOwned(session, id)?.let {
            if (it.status == TransferStatus.RUNNING) it.copy(status = TransferStatus.PAUSED) else it
        }
    }

    internal fun update(session: CraftSession, item: TransferItem) = synchronized(lock) {
        val previous = readOwned(session, item.id) ?: throw IOException("找不到這筆上傳。")
        check(previous.base == item.base && previous.userId == item.userId &&
            previous.status !in discardedStates &&
            (previous.uploadId == null || previous.uploadId == item.uploadId))
        write(item)
    }

    internal fun source(id: String): File {
        require(isTransferId(id))
        val file = File(File(intakeDirectory, id), "source")
        require(file.canonicalFile == file) { "暫存影片路徑無效。" }
        return file
    }

    private fun readOwned(session: CraftSession, id: String) =
        read(id)?.takeIf { session.owns(it.base, it.userId) }

    private fun recordsOwned(session: CraftSession): List<TransferItem> =
        directory.listFiles().orEmpty()
            .map { it.name.removeSuffix(".new").removeSuffix(".bak") }
            .filter(::isTransferId)
            .distinct()
            .mapNotNull { readOwned(session, it) }

    private suspend fun finishLocalDiscard(session: CraftSession, id: String) {
        val source = source(id)
        val released = intake.releaseHandedOff(id, requiredOwner = "${session.base}\n${session.userId}")
        if (!released && source.exists()) throw IOException("無法確認暫存影片的交接，請稍後再清理。")
        synchronized(lock) {
            val item = readOwned(session, id)
            if (item?.status == TransferStatus.DISCARD_PENDING) {
                write(item.copy(status = TransferStatus.DISCARDED, error = null))
            }
        }
    }

    private fun TransferItem.displayState(): TransferItem {
        val running = TransferRuns.isRunning(id, base, userId)
        return when {
            running && status != TransferStatus.COMPLETED -> copy(status = TransferStatus.RUNNING)
            !running && status == TransferStatus.RUNNING -> copy(status = TransferStatus.PAUSED)
            else -> this
        }
    }

    private fun record(id: String): AtomicFile {
        require(isTransferId(id))
        return AtomicFile(File(directory, id))
    }

    private fun read(id: String): TransferItem? = try {
        record(id).openRead().reader(Charsets.UTF_8).use { input ->
            gson.fromJson(input, TransferItem::class.java)
                ?: throw IOException("手機上的上傳記錄無法讀取。")
        }
    } catch (_: FileNotFoundException) {
        null
    } catch (error: JsonParseException) {
        throw IOException("手機上的上傳記錄無法讀取。", error)
    }

    private fun write(item: TransferItem) {
        record(item.id).writeDurably(gson.toJson(item).encodeToByteArray())
        notifyChanges()
    }

    internal companion object {
        private val lock = Any()
        private val gson = Gson()
        private val observers = CopyOnWriteArraySet<() -> Unit>()
        private val discardedStates = setOf(TransferStatus.DISCARD_PENDING, TransferStatus.DISCARDED)

        fun notifyChanges() {
            if (observers.isEmpty()) return
            Handler(Looper.getMainLooper()).post { observers.forEach { it() } }
        }

        private fun isTransferId(value: String) = try {
            UUID.fromString(value).toString() == value
        } catch (_: IllegalArgumentException) {
            false
        }
    }
}

internal data class TransferRun(
    val id: String,
    val session: CraftSession,
    val cancellation: ApiCancellation = ApiCancellation(),
    val cloudCancellation: PCloudCancellation = PCloudCancellation(),
) {
    fun cancel() {
        cancellation.cancel()
        cloudCancellation.cancel()
    }
}

internal object TransferRuns {
    private val runs = mutableMapOf<String, TransferRun>()
    // Bytes written to OkHttp are display-only. Never use them as a resume offset.
    private val live = MutableStateFlow<Map<String, UploadProgress>>(emptyMap())
    val progress = live.asStateFlow()

    @Synchronized fun report(run: TransferRun, progress: UploadProgress) {
        if (runs[run.id] === run && !run.cancellation.cancelled) {
            live.value = live.value + (run.id to progress)
        }
    }

    @Synchronized fun reserve(run: TransferRun): Boolean =
        runs.putIfAbsent(run.id, run) == null

    @Synchronized fun find(id: String): TransferRun? = runs[id]

    @Synchronized fun isRunning(id: String, base: String, userId: String): Boolean =
        runs[id]?.session?.owns(base, userId) == true

    @Synchronized fun release(run: TransferRun) {
        if (runs[run.id] === run) {
            runs.remove(run.id)
            live.value = live.value - run.id
        }
    }

    @Synchronized fun cancelAll() = runs.values.forEach { it.cancel() }
}
