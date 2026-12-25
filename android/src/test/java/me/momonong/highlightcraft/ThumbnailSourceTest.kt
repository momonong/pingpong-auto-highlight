package me.momonong.highlightcraft

import android.app.Application
import java.io.IOException
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], application = Application::class)
class ThumbnailSourceTest {
    @Test fun seeksReuseBlocksAndStayWithinOneMiB() {
        val block = THUMBNAIL_BLOCK_BYTES
        val total = block * 12L + 5
        val offsets = mutableListOf<Long>()
        ThumbnailSource { start, etag ->
            assertEquals(if (offsets.isEmpty()) null else "rev1", etag)
            offsets += start
            val bytes = ByteArray(minOf(total - start, block.toLong()).toInt()) { (start / block).toByte() }
            ThumbnailBlock(bytes, total, "rev1")
        }.use { source ->
            val buffer = ByteArray(5)
            assertEquals(3, source.readAt(block - 1L, buffer, 1, 3))
            assertArrayEquals(byteArrayOf(0, 0, 1, 1, 0), buffer)
            assertEquals(2, source.readAt(total - 2, buffer, 0, 5))
            assertEquals(-1, source.readAt(total, buffer, 0, 1))
            assertEquals(1, source.readAt(0, buffer, 0, 1))
            assertEquals(1, source.readAt(block * 2L, buffer, 0, 1))
            assertThrows(IOException::class.java) { source.readAt(block * 3L, buffer, 0, 1) }
            assertEquals(listOf(0L, block.toLong(), block * 12L, block * 2L), offsets)
        }
    }

    @Test fun refusesToCombineBytesFromDifferentRevisions() {
        ThumbnailSource { start, _ ->
            ThumbnailBlock(byteArrayOf(1), THUMBNAIL_BLOCK_BYTES * 2L, "rev-$start")
        }.use { source ->
            assertThrows(IOException::class.java) {
                source.readAt(THUMBNAIL_BLOCK_BYTES.toLong(), ByteArray(1), 0, 1)
            }
        }
    }
}
