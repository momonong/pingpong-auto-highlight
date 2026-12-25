package me.momonong.highlightcraft

import android.graphics.Bitmap
import android.media.MediaDataSource
import android.media.MediaMetadataRetriever
import java.io.File
import java.io.IOException

internal const val THUMBNAIL_BLOCK_BYTES = 256 * 1024
internal data class ThumbnailBlock(val data: ByteArray, val size: Long, val etag: String?)

/** A decoder may seek to the MP4 index at the end. Bound each thumbnail to four requests / 1 MiB. */
internal class ThumbnailSource(
    private val fetch: (Long, String?) -> ThumbnailBlock,
) : MediaDataSource() {
    private val first = fetch(0, null)
    private val blocks = mutableMapOf(0L to first.data)
    private var remaining = 3

    override fun getSize() = first.size

    @Synchronized
    override fun readAt(position: Long, buffer: ByteArray, offset: Int, size: Int): Int {
        if (size == 0) return 0
        if (position < 0 || position >= first.size) return -1
        val length = minOf(size.toLong(), first.size - position).toInt()
        var copied = 0
        while (copied < length) {
            val cursor = position + copied
            val start = cursor - cursor % THUMBNAIL_BLOCK_BYTES
            val bytes = blocks.getOrPut(start) {
                if (remaining <= 0) throw IOException("已達縮圖讀取上限。")
                remaining--
                val next = fetch(start, first.etag)
                if (next.size != first.size || next.etag != first.etag) throw IOException("影片已更新。")
                next.data
            }
            val from = (cursor - start).toInt()
            val count = minOf(bytes.size - from, length - copied)
            if (count <= 0) throw IOException("影片片段不完整。")
            bytes.copyInto(buffer, offset + copied, from, from + count)
            copied += count
        }
        return copied
    }

    @Synchronized
    override fun close() {
        remaining = 0
        blocks.clear()
    }
}

internal fun readFilmFrame(
    width: Int, height: Int,
    setSource: MediaMetadataRetriever.() -> Unit,
): Bitmap? {
    val reader = MediaMetadataRetriever()
    return try {
        reader.setSource()
        reader.getScaledFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC, width, height)
    } catch (_: IOException) {
        null // An unavailable frame must not prevent opening the recording.
    } catch (_: RuntimeException) {
        null // Android reports unsupported containers and codecs as runtime exceptions.
    } finally {
        runCatching { reader.release() }
    }
}

internal fun File.libraryFrame(): Bitmap? =
    if (isFile) readFilmFrame(256, 144) { setDataSource(absolutePath) } else null
