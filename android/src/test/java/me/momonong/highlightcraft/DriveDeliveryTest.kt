package me.momonong.highlightcraft

import android.app.Application
import android.content.Intent
import android.provider.OpenableColumns
import androidx.test.core.app.ApplicationProvider
import java.io.File
import java.io.FileNotFoundException
import java.util.UUID
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk=[28], application=Application::class)
class DriveDeliveryTest {
    private val app = ApplicationProvider.getApplicationContext<Application>()

    private fun original(name: String, bytes: ByteArray): DriveOriginal {
        val id = UUID.randomUUID().toString()
        val dir = File(app.noBackupFilesDir, "intake/$id")
        assertTrue(dir.mkdirs())
        dir.resolve("source").writeBytes(bytes)
        return DriveOriginal(id, name, bytes.size.toLong())
    }

    @Test fun driveReadsOnlySelectedPrivateStreamsWithOriginalNamesAndSizes() {
        val first = original("今天 01.mp4", byteArrayOf(1, 2))
        val second = original("今天 02.mp4", byteArrayOf(3))
        val single = sendOriginalsToDrive(app, listOf(second))
        assertEquals(Intent.ACTION_SEND, single.action)
        val intent = sendOriginalsToDrive(app, listOf(first, second))
        assertEquals(Intent.ACTION_SEND_MULTIPLE, intent.action)
        assertEquals(GOOGLE_DRIVE_PACKAGE, intent.`package`)
        assertEquals(Intent.FLAG_GRANT_READ_URI_PERMISSION, intent.flags)
        val clips = requireNotNull(intent.clipData)
        assertEquals(2, clips.itemCount)
        val uri = clips.getItemAt(0).uri
        val resolver = app.contentResolver
        assertArrayEquals(byteArrayOf(1, 2), resolver.openInputStream(uri)!!.use { it.readBytes() })
        assertArrayEquals(byteArrayOf(3), resolver.openInputStream(clips.getItemAt(1).uri)!!.use { it.readBytes() })
        resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)!!.use {
            assertTrue(it.moveToFirst())
            assertEquals(first.name, it.getString(0))
            assertEquals(first.bytes, it.getLong(1))
        }
        assertThrows(SecurityException::class.java) { resolver.openFileDescriptor(uri, "rw") }
        assertThrows(FileNotFoundException::class.java) { sendOriginalsToDrive(app, listOf(first.copy(bytes=3))) }
        assertThrows(FileNotFoundException::class.java) { sendOriginalsToDrive(app, listOf(first.copy(id=".."))) }
    }

}
