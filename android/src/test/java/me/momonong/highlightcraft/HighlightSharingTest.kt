package me.momonong.highlightcraft

import android.app.Application
import android.content.Intent
import android.net.Uri
import android.provider.OpenableColumns
import androidx.test.core.app.ApplicationProvider
import java.io.File
import java.io.IOException
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk=[28], application=Application::class)
@Suppress("DEPRECATION")
class HighlightSharingTest {
    private val app = ApplicationProvider.getApplicationContext<Application>()
    private val point = HighlightVideo("point_001_rank_02.mp4", HighlightKind.Point, 1)
    private val reel = HighlightVideo("best_points_reel.mp4", HighlightKind.Reel)

    @Before fun attachTheManifestProvider() {
        app.contentResolver.acquireContentProviderClient("${app.packageName}.highlights")!!.close()
    }

    @Test fun theReceiverCanReadExactlyTheSelectedAttachmentsWithoutLoggingIn() {
        val second = point.copy(filename = "point_002_rank_01.mp4", number = 2)
        val payloads = mapOf(point to byteArrayOf(11, 12), second to byteArrayOf(21), reel to byteArrayOf(41))
        fun receive(videos: List<HighlightVideo>): Intent {
            val prepared = prepareHighlightShare(app, "週末球賽.mp4", videos) { video, file ->
                file.writeBytes(payloads.getValue(video))
            }
            val chooser = prepared.chooser
            assertEquals(Intent.ACTION_CHOOSER, chooser.action)
            return requireNotNull(chooser.getParcelableExtra(Intent.EXTRA_INTENT))
        }
        val batch = receive(listOf(second, point))
        assertEquals(Intent.ACTION_SEND_MULTIPLE, batch.action)
        assertEquals("video/mp4", batch.type)
        assertNull(batch.`package`)
        assertEquals(Intent.FLAG_GRANT_READ_URI_PERMISSION, batch.flags)
        val streams = requireNotNull(batch.getParcelableArrayListExtra<Uri>(Intent.EXTRA_STREAM))
        assertEquals(2, streams.size)
        listOf(second, point).forEachIndexed { index, video ->
            val uri = streams[index]
            assertEquals(uri, batch.clipData!!.getItemAt(index).uri)
            assertEquals("${app.packageName}.highlights", uri.authority)
            assertArrayEquals(payloads[video], app.contentResolver.openInputStream(uri)!!.use { it.readBytes() })
            app.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)!!.use {
                assertTrue(it.moveToFirst())
                assertEquals("週末球賽・${video.label}.mp4", it.getString(0))
            }
        }
        val single = receive(listOf(reel))
        assertEquals(Intent.ACTION_SEND, single.action)
        assertEquals(single.clipData!!.getItemAt(0).uri, single.getParcelableExtra<Uri>(Intent.EXTRA_STREAM))
    }

    @Test fun failedPreparationRemovesTheWholeBatchAndUnrelatedVideosCannotBeShared() {
        val root = File(app.cacheDir, "shared-highlights")
        val before = root.list().orEmpty().toSet()
        assertThrows(IOException::class.java) {
            prepareHighlightShare(app, "比賽", listOf(point, reel)) { video, file ->
                file.writeBytes(byteArrayOf(1))
                if (video == reel) throw IOException("interrupted")
            }
        }
        assertEquals(before, root.list().orEmpty().toSet())
        assertThrows(IllegalArgumentException::class.java) {
            prepareHighlightShare(app, "比賽", listOf(point.copy(kind = HighlightKind.Other))) { _, _ -> fail() }
        }
    }
}
