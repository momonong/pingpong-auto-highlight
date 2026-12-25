package me.momonong.highlightcraft

import java.io.File
import java.io.IOException
import java.security.MessageDigest
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.filterNotNull
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext

internal data class PlaybackMedia(val file: File, val fromCache: Boolean = false)

internal data class PlaybackKey(val owner: String, val job: String, val filename: String, val revision: String?)

internal class PlaybackCache(
    private val directory: File,
    private val scope: CoroutineScope,
    private val maxBytes: Long = 1024L * 1024 * 1024,
    private val now: () -> Long = System::currentTimeMillis,
) {
    private data class Transfer(val file: Deferred<File>, val progress: MutableStateFlow<Pair<Long, Long?>?>)

    private val gate = Mutex()
    private val downloads = Semaphore(2)
    private val pending = mutableMapOf<PlaybackKey, Transfer>()

    /** Thumbnails may reuse an existing clip, but never start a playback download. */
    fun cachedFile(key: PlaybackKey): File? = target(key).takeIf {
        it.isFile && it.length() > 0 && !expired(it)
    }

    suspend fun open(
        key: PlaybackKey,
        onProgress: (Long, Long?) -> Unit = { _, _ -> },
        download: suspend (File, (Long, Long?) -> Unit) -> Unit,
    ): PlaybackMedia {
        val target = target(key)
        val transfer = withContext(Dispatchers.IO) {
            gate.withLock {
                if (target.isFile && target.length() > 0 && !expired(target)) {
                    target.setLastModified(now())
                    null
                } else {
                    check(directory.isDirectory || directory.mkdirs()) { "無法建立影片快取。" }
                    pending.getOrPut(key) { startTransfer(key, target, download) }
                }
            }
        }
        if (transfer == null) return PlaybackMedia(target, fromCache = true)
        return coroutineScope {
            val updates = launch {
                transfer.progress.filterNotNull().collect { (count, total) -> onProgress(count, total) }
            }
            try {
                PlaybackMedia(transfer.file.await())
            } finally {
                updates.cancel()
            }
        }
    }

    private fun startTransfer(
        key: PlaybackKey,
        target: File,
        download: suspend (File, (Long, Long?) -> Unit) -> Unit,
    ): Transfer {
        val progress = MutableStateFlow<Pair<Long, Long?>?>(null)
        val transfer = scope.async(Dispatchers.IO, start = CoroutineStart.LAZY) {
            val task = coroutineContext[Job]
            var staging: File? = null
            try {
                val file = File.createTempFile("playback-", ".pending", directory)
                staging = file
                downloads.withPermit { download(file) { bytes, total -> progress.value = bytes to total } }
                gate.withLock {
                    coroutineContext.ensureActive()
                    if (!file.isFile || file.length() == 0L || !file.renameTo(target)) {
                        throw IOException("無法儲存已下載的影片。")
                    }
                    target.setLastModified(now())
                    pruneFiles(keep = target)
                }
                target
            } finally {
                staging?.delete()
                withContext(NonCancellable) {
                    gate.withLock {
                        if (pending[key]?.file === task) pending.remove(key)
                    }
                }
            }
        }
        transfer.start()
        return Transfer(transfer, progress)
    }

    suspend fun prune() = withContext(Dispatchers.IO) { gate.withLock { pruneFiles() } }

    suspend fun clear() = withContext(Dispatchers.IO) {
        gate.withLock {
            pending.values.forEach { it.file.cancel() }
            pending.clear()
            directory.listFiles()?.forEach { it.delete() }
        }
    }

    private fun pruneFiles(keep: File? = null) {
        var total = keep?.length() ?: 0L
        directory.listFiles().orEmpty()
            .filter { it.isFile && it != keep && it.extension == "mp4" }
            .sortedByDescending(File::lastModified)
            .forEach { file ->
                val size = file.length()
                if (size == 0L || expired(file) || total + size > maxBytes) file.delete()
                else total += size
            }
        directory.listFiles().orEmpty()
            .filter { it.isFile && (it.extension == "pending" || it.extension == "part") && expired(it) }
            .forEach { it.delete() }
    }

    private fun expired(file: File): Boolean = now() - file.lastModified() >= 24 * 60 * 60 * 1000L

    private fun target(key: PlaybackKey): File {
        val identity = listOf(key.owner, key.job, key.filename, key.revision.orEmpty()).joinToString("\u0000")
        val hash = MessageDigest.getInstance("SHA-256").digest(identity.toByteArray())
        return directory.resolve(hash.joinToString("") { "%02x".format(it) } + ".mp4")
    }
}
