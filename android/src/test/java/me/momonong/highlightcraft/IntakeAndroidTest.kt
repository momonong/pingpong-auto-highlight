package me.momonong.highlightcraft

import android.app.Application
import android.content.ClipData
import android.content.ContentProvider
import android.content.ContentValues
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ProviderInfo
import android.database.Cursor
import android.database.MatrixCursor
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.os.Process
import android.os.Looper
import android.provider.OpenableColumns
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.ViewModelStore
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import com.google.gson.JsonParser
import java.io.File
import java.io.FileNotFoundException
import java.util.concurrent.ConcurrentHashMap
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import javax.crypto.KeyGenerator

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], application = IntakeAndroidTest.GrantApplication::class)
class IntakeAndroidTest {
    private val first = Uri.parse("content://$authority/one")
    private val second = Uri.parse("content://$authority/two")
    private val firstBytes = byteArrayOf(1, 2, 3)
    private val secondBytes = byteArrayOf(4, 5, 6, 7)
    private lateinit var app: GrantApplication

    @Before fun installVideoProvider() {
        app = RuntimeEnvironment.getApplication() as GrantApplication
        fixtureFile(app.cacheDir, first).writeBytes(firstBytes)
        fixtureFile(app.cacheDir, second).writeBytes(secondBytes)
        Robolectric.buildContentProvider(VideoProvider::class.java).create(ProviderInfo().apply {
            authority = IntakeAndroidTest.authority
            grantUriPermissions = true
        })
    }

    @Test fun sharesUseStreamExtrasAndPreserveOrderWithClipDataFallback() {
        val request = IntakeIntents.newRequestId()
        val clip = ClipData.newRawUri("影片", first).apply { addItem(ClipData.Item(second)) }
        val single = share(Intent.ACTION_SEND).putExtra(Intent.EXTRA_STREAM, first).apply { clipData = clip }
        val multiple = share(Intent.ACTION_SEND_MULTIPLE)
            .putParcelableArrayListExtra(Intent.EXTRA_STREAM, arrayListOf(second, first)).apply { clipData = clip }
        val clipOnly = share(Intent.ACTION_SEND_MULTIPLE).apply { clipData = clip }

        assertEquals(listOf(first), IntakeIntents.fromShare(single, request).map { it.uri })
        assertEquals(listOf(second, first), IntakeIntents.fromShare(multiple, request).map { it.uri })
        assertEquals(listOf(first, second), IntakeIntents.fromShare(clipOnly, request).map { it.uri })
        assertEquals(IntakeIntents.fromShare(multiple, request), IntakeIntents.fromShare(Intent(multiple), request))
    }

    @Test fun incomingShareWaitsForDestinationAndExplicitCloudUploadReleasesOnlyTheVerifiedCopy() {
        val backendFixture = System.getenv("HIGHLIGHTCRAFT_TEST_ACCOUNTS")?.let(::File)
        val video = if (backendFixture != null) {
            val name = backendFixture.reader().use { JsonParser.parseReader(it).asJsonObject.get("media").asString }
            File(backendFixture.parentFile, name).readBytes()
        } else "short video fixture".encodeToByteArray()
        fixtureFile(app.cacheDir, first).writeBytes(video)
        app.readGrants += first
        val account = PCloudAccount(PCloudRegion.EU, 5392388571, "synthetic@example.invalid", "fixture-token")
        val session = CraftSession.fromCloud(account)
        val fixture = PCloudApiTest().UploadFixture(video)
        val provider = PCloudApi(fixture)
        val aes = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
        val sessions = SessionStore(app) { aes }
        sessions.save(session)
        val owner = ViewModelStore()
        val model = ViewModelProvider.create(owner, viewModelFactory {
            initializer { StudioModel(app, provider) }
        })[StudioModel::class]
        val queue = TransferStore(app)
        val intent = share(Intent.ACTION_SEND).putExtra(Intent.EXTRA_STREAM, first)
        val sources = IntakeIntents.fromShare(intent, IntakeIntents.newRequestId())
        val id = sources.single().id
        val service = Robolectric.buildService(TransferService::class.java).create()
        try {
            model.receive(sources)
            fun waitFor(key: String) {
                val deadline = System.nanoTime() + 10_000_000_000
                while (model.screen.value.suggestedKey != key && System.nanoTime() < deadline) {
                    shadowOf(Looper.getMainLooper()).idle()
                    Thread.sleep(10)
                }
                assertEquals(key, model.screen.value.suggestedKey)
            }
            waitFor("draft/$id")
            assertNull(queue.findCheckpoint(session, id))
            val original = requireNotNull(model.screen.value.films.single { it.id == id }.driveOriginal)
            assertEquals(Intent.ACTION_SEND, sendOriginalsToDrive(app, listOf(original)).action)
            model.submit(id)
            waitFor("transfer/$id")
            assertEquals(TransferService::class.java.name, shadowOf(app).nextStartedService.component?.className)
            val run = requireNotNull(TransferRuns.find(id))
            service.get().upload(run, provider)
            assertEquals(TransferStatus.FAILED, queue.findCheckpoint(session, id)?.status)
            assertArrayEquals(video, queue.source(id).readBytes())
            service.get().upload(run, provider)
            val received = requireNotNull(queue.findCheckpoint(session, id))
            assertEquals(TransferStatus.COMPLETED, received.status)
            assertTrue(requireNotNull(received.cloudFileId) > 0)
            assertEquals("https://my.pcloud.com/#page=filemanager&folder=33", received.cloudFolderUrl)
            assertEquals(1, fixture.saved)
            assertTrue(!queue.source(id).exists())
            assertArrayEquals(video, fixtureFile(app.cacheDir, first).readBytes())
        } finally {
            TransferRuns.find(id)?.let(TransferRuns::release)
            owner.clear()
            service.destroy()
            sessions.clear()
        }
    }

    @Test fun grantedVideoStreamsWithTheSameNameStaySeparateAcrossAccounts() = runBlocking {
        val multiple = share(Intent.ACTION_SEND_MULTIPLE)
            .putParcelableArrayListExtra(Intent.EXTRA_STREAM, arrayListOf(first, second))
        val sources = IntakeIntents.fromShare(multiple, IntakeIntents.newRequestId())
        app.readGrants.addAll(sources.map { it.uri })
        val repository = IntakeRepository(app)
        val firstDraft = repository.add(sources[0].uri, sources[0].id, "account-a")
        val secondDraft = repository.add(sources[1].uri, sources[1].id, "account-b")
        app.readGrants.clear()
        val restored = IntakeRepository(app)

        assertEquals("match.mp4", firstDraft.displayName)
        assertEquals(firstDraft.displayName, secondDraft.displayName)
        assertEquals("video/mp4", firstDraft.mimeType)
        assertEquals(3L, firstDraft.sizeBytes)
        assertEquals(4L, secondDraft.sizeBytes)
        assertNotEquals(firstDraft.file, secondDraft.file)
        assertArrayEquals(firstBytes, firstDraft.file.readBytes())
        assertArrayEquals(secondBytes, secondDraft.file.readBytes())
        assertEquals(listOf(firstDraft), restored.restore("account-a"))
        assertEquals(listOf(secondDraft), restored.restore("account-b"))
        assertTrue(restored.restore().isEmpty())
        assertEquals(firstDraft, restored.add(sources[0].uri, sources[0].id, "account-a"))
    }

    @Test fun shareReadFlagAloneDoesNotGrantAccessToTheUri() {
        val intent = Intent(Intent.ACTION_SEND).setType("video/mp4").putExtra(Intent.EXTRA_STREAM, second)
        val request = IntakeIntents.newRequestId()
        assertTrue(IntakeIntents.fromShare(intent, request).isEmpty())
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        val source = IntakeIntents.fromShare(intent, request).single()
        app.readGrants += first
        val repository = IntakeRepository(app)

        val failure = assertThrows(IntakeException::class.java) {
            runBlocking { repository.add(source.uri, source.id) }
        }

        assertEquals(IntakeFailure.ACCESS_DENIED, failure.reason)
        assertTrue(runBlocking { repository.restore() }.isEmpty())
    }

    @Test fun pickerAllowsMultipleOpenableVideosAndCopiesATemporarilyGrantedResult() = runBlocking {
        val picker = IntakeIntents.openVideo()
        assertEquals(Intent.ACTION_OPEN_DOCUMENT, picker.action)
        assertEquals("video/*", picker.type)
        assertTrue(picker.hasCategory(Intent.CATEGORY_OPENABLE))
        assertTrue(picker.getBooleanExtra(Intent.EXTRA_ALLOW_MULTIPLE, false))
        assertEquals(0, picker.flags and Intent.FLAG_GRANT_WRITE_URI_PERMISSION)

        val result = Intent().setData(first).addFlags(
            Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION,
        )
        app.readGrants += first
        val draft = IntakeRepository(app).add(requireNotNull(result.data))

        assertArrayEquals(firstBytes, draft.file.readBytes())
        assertTrue(app.contentResolver.persistedUriPermissions.isEmpty())
    }

    private fun share(action: String) = Intent(action).setType("video/mp4")
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)

    class GrantApplication : Application() {
        // Robolectric's ActivityManager is a null proxy, so supply the OS grant decision at this boundary.
        val readGrants: MutableSet<Uri> = ConcurrentHashMap.newKeySet()

        override fun checkUriPermission(uri: Uri, pid: Int, uid: Int, modeFlags: Int): Int =
            if (uri in readGrants && pid == Process.myPid() && uid == Process.myUid() &&
                modeFlags == Intent.FLAG_GRANT_READ_URI_PERMISSION
            ) PackageManager.PERMISSION_GRANTED else PackageManager.PERMISSION_DENIED
    }

    class VideoProvider : ContentProvider() {
        override fun onCreate() = true

        override fun query(
            uri: Uri,
            projection: Array<out String>?,
            selection: String?,
            selectionArgs: Array<out String>?,
            sortOrder: String?,
        ): Cursor {
            val source = fixtureFile(requireNotNull(context).cacheDir, uri)
            return MatrixCursor(arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE)).apply {
                addRow(arrayOf<Any>("match.mp4", source.length()))
            }
        }

        override fun getType(uri: Uri) = "video/mp4"

        override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor {
            if (mode != "r") throw FileNotFoundException("Read only")
            return ParcelFileDescriptor.open(fixtureFile(requireNotNull(context).cacheDir, uri),
                ParcelFileDescriptor.MODE_READ_ONLY)
        }

        override fun insert(uri: Uri, values: ContentValues?): Uri? = throw UnsupportedOperationException()
        override fun update(uri: Uri, values: ContentValues?, selection: String?, selectionArgs: Array<out String>?): Int =
            throw UnsupportedOperationException()
        override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?): Int =
            throw UnsupportedOperationException()
    }

    private companion object {
        const val authority = "fixture.external.videos"

        fun fixtureFile(cacheDir: File, uri: Uri): File = cacheDir.resolve("fixture-${uri.lastPathSegment}.mp4")
    }
}
