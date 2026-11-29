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

    @Test fun oneOrManyPointsProduceOneReadableNamedMp4() {
        val second = point.copy(filename = "point_002_rank_01.mp4", number = 2)
        val bytes = byteArrayOf(11, 12, 21)
        for ((selection, label) in listOf(listOf(second, point) to "自選精華（2 球）",
            listOf(point) to "第 1 球", listOf(reel) to "整場精華")) {
            var downloads = 0
            val prepared = prepareHighlightShare(app, "週末球賽.mp4", selection) { file ->
                downloads++
                file.writeBytes(bytes)
            }
            try {
                assertEquals(1, downloads)
                assertEquals(Intent.ACTION_CHOOSER, prepared.chooser.action)
                val send = requireNotNull(prepared.chooser.getParcelableExtra<Intent>(Intent.EXTRA_INTENT))
                assertEquals(Intent.ACTION_SEND, send.action)
                assertEquals("video/mp4", send.type)
                assertNull(send.`package`)
                assertEquals(Intent.FLAG_GRANT_READ_URI_PERMISSION, send.flags)
                assertEquals(1, send.clipData!!.itemCount)
                val stream = requireNotNull(send.getParcelableExtra<Uri>(Intent.EXTRA_STREAM))
                assertEquals(stream, send.clipData!!.getItemAt(0).uri)
                assertEquals("${app.packageName}.highlights", stream.authority)
                assertArrayEquals(bytes, app.contentResolver.openInputStream(stream)!!.use { it.readBytes() })
                app.contentResolver.query(stream, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)!!.use {
                    assertTrue(it.moveToFirst())
                    assertEquals("週末球賽・$label.mp4", it.getString(0))
                }
                assertArrayEquals(bytes, prepared.file.readBytes())
            } finally { prepared.discard() }
        }
    }

    @Test fun failureLeavesNoPartialShareAndReelsCannotBeMixedWithPoints() {
        val root = File(app.cacheDir, "shared-highlights")
        val before = root.list().orEmpty().toSet()
        assertThrows(IOException::class.java) {
            prepareHighlightShare(app, "比賽", listOf(point)) { file ->
                file.writeBytes(byteArrayOf(1))
                throw IOException("interrupted")
            }
        }
        assertEquals(before, root.list().orEmpty().toSet())
        for (invalid in listOf(emptyList(), listOf(point, reel), listOf(point.copy(kind = HighlightKind.Other)))) {
            assertThrows(IllegalArgumentException::class.java) {
                prepareHighlightShare(app, "比賽", invalid) { fail() }
            }
        }
    }
}
