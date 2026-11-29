package me.momonong.highlightcraft

import android.app.Activity
import android.app.Application
import android.content.ComponentName
import android.content.ContentProvider
import android.content.ContentValues
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ProviderInfo
import android.database.Cursor
import android.net.Uri
import android.os.Bundle
import android.os.Looper
import android.os.ParcelFileDescriptor
import android.provider.DocumentsContract
import androidx.activity.ComponentActivity
import androidx.activity.viewModels
import androidx.lifecycle.viewmodel.initializer
import androidx.lifecycle.viewmodel.viewModelFactory
import java.io.File
import java.io.IOException
import java.io.OutputStream
import java.util.UUID
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import javax.crypto.KeyGenerator
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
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
import org.robolectric.android.controller.ActivityController
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowActivity.IntentForResult

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], application = Application::class)
class HighlightDocumentSaverTest {
    private lateinit var app: Application
    private val key = KeyGenerator.getInstance("AES").apply { init(256) }.generateKey()
    private lateinit var sessions: SessionStore
    private val owner = session("7")
    private val bytes = ByteArray(140_011) { (it % 251).toByte() }
    private val document = DocumentsContract.buildDocumentUri(AUTHORITY, "picked.mp4")
    private lateinit var target: File
    private lateinit var controller: ActivityController<SaverActivity>

    @Before fun start() {
        app = RuntimeEnvironment.getApplication()
        sessions = SessionStore(app) { key }
        target = File(app.cacheDir, "picked.mp4")
        val provider = ProviderInfo().apply {
            authority = AUTHORITY
            name = SaveProvider::class.java.name
            packageName = app.packageName
            applicationInfo = app.applicationInfo
            exported = true
            grantUriPermissions = true
        }
        Robolectric.buildContentProvider(SaveProvider::class.java).create(provider)
        shadowOf(app.packageManager).apply {
            addOrUpdateProvider(provider)
            addIntentFilterForProvider(ComponentName(provider.packageName, provider.name),
                IntentFilter("android.content.action.DOCUMENTS_PROVIDER"))
        }
        sessions.save(owner)
        target.writeBytes(byteArrayOf())
        controller = Robolectric.buildActivity(SaverActivity::class.java).setup()
        await { controller.get().studio.screen.value.initialized }
        val state = controller.get().studio.screen.value
        assertEquals("Fixture login workspace (error: ${state.error})", owner.base, state.workspaceSession?.base)
        assertEquals("Fixture login user", owner.userId, state.workspaceSession?.userId)
    }

    @After fun stop() {
        if (::controller.isInitialized) controller.pause().stop().destroy()
        sessions.clear()
    }

    @Test fun opensTheMpeg4CreateDialogAndCopiesAllBytesToTheReturnedDocument() {
        val source = prepared()
        val request = launch(source)
        assertEquals(Intent.ACTION_CREATE_DOCUMENT, request.intent.action)
        assertEquals("video/mp4", request.intent.type)
        assertEquals("復成・所選精華.mp4", request.intent.getStringExtra(Intent.EXTRA_TITLE))
        assertTrue(request.intent.hasCategory(Intent.CATEGORY_OPENABLE))
        deliver(request)

        await { controller.get().studio.screen.value.message != null }
        assertArrayEquals(bytes, target.readBytes())
        assertFalse(source.parentFile!!.exists())
    }

    @Test fun aParallelPickerIsRejectedAndCancellingDoesNotTouchTheReturnedDocument() {
        val first = prepared()
        val second = prepared()
        val request = launch(first)
        assertThrows(IllegalStateException::class.java) {
            controller.get().saver.launch(second, "第二支.mp4", owner)
        }
        assertNull(shadowOf(controller.get()).nextStartedActivityForResult)
        target.writeBytes(byteArrayOf(8, 6, 7))
        assertTrue(controller.get().activityResultRegistry.dispatchResult(
            request.requestCode, Activity.RESULT_CANCELED, Intent().setData(document),
        ))

        assertEquals(Intent.ACTION_CREATE_DOCUMENT, launch(second).intent.action)
        await { !first.parentFile!!.exists() }
        assertArrayEquals(byteArrayOf(8, 6, 7), target.readBytes())
        assertTrue(second.isFile)
    }

    @Test fun anExistingDocumentIsPreservedEvenIfReturnedAsASuccessfulResult() {
        val source = prepared()
        target.writeBytes(byteArrayOf(3, 1, 4))
        deliver(launch(source))

        await { controller.get().studio.screen.value.error != null }
        assertArrayEquals(byteArrayOf(3, 1, 4), target.readBytes())
        assertFalse(source.parentFile!!.exists())
        assertNull(controller.get().studio.screen.value.message)
    }

    @Test fun aTreeScopedUriIdentifyingOneDocumentCanBeSaved() {
        val source = prepared()
        val tree = DocumentsContract.buildTreeDocumentUri(AUTHORITY, "folder")
        val singleDocument = DocumentsContract.buildDocumentUriUsingTree(tree, "picked.mp4")
        deliver(launch(source), singleDocument)

        await { controller.get().studio.screen.value.message != null }
        assertArrayEquals(bytes, target.readBytes())
        assertFalse(source.parentFile!!.exists())
    }

    @Test fun aWriteFailureRemovesThePartiallyWrittenNewDocument() {
        val source = prepared()
        shadowOf(app.contentResolver).registerOutputStream(document, object : OutputStream() {
            override fun write(value: Int) {
                target.appendBytes(byteArrayOf(value.toByte()))
                throw IOException("disk full")
            }
        })
        deliver(launch(source))

        await { controller.get().studio.screen.value.error != null }
        assertFalse(target.exists())
        assertFalse(source.parentFile!!.exists())
        assertNull(controller.get().studio.screen.value.message)
    }

    @Test fun aRecreatedActivityCanFinishThePendingSaveForTheSameAccount() {
        val source = prepared()
        val request = launch(source)
        recreate()
        deliver(request)

        await { controller.get().studio.screen.value.message != null }
        assertArrayEquals(bytes, target.readBytes())
        assertFalse(source.parentFile!!.exists())
    }

    @Test fun rotatingDuringTheCopyKeepsTheFirstSaveExclusiveUntilItFinishes() {
        val first = prepared()
        val second = prepared()
        val writing = CountDownLatch(1)
        val release = CountDownLatch(1)
        shadowOf(app.contentResolver).registerOutputStream(document, object : OutputStream() {
            override fun write(value: Int) = error("Expected a block write")

            override fun write(data: ByteArray, offset: Int, length: Int) {
                writing.countDown()
                check(release.await(5, TimeUnit.SECONDS))
                target.appendBytes(data.copyOfRange(offset, offset + length))
            }
        })
        deliver(launch(first))
        try {
            await { writing.count == 0L }
            controller.recreate()
            assertThrows(IllegalStateException::class.java) {
                controller.get().saver.launch(second, "第二支.mp4", owner)
            }
        } finally {
            release.countDown()
        }

        await { controller.get().studio.screen.value.message != null }
        assertArrayEquals(bytes, target.readBytes())
        assertFalse(first.parentFile!!.exists())
        assertTrue(second.isFile)
    }

    @Test fun aRecreatedActivityUnderAnotherAccountDoesNotWriteThePreviousAccountsBytes() {
        val source = prepared()
        val request = launch(source)
        recreate(session("8"))
        deliver(request)

        await { controller.get().studio.screen.value.error != null }
        assertArrayEquals(byteArrayOf(), target.readBytes())
        assertFalse(source.parentFile!!.exists())
        assertNull(controller.get().studio.screen.value.message)
    }

    @Test fun aColdStartConfirmsACompletedDocumentFromItsExactContents() {
        val receipt = simulateProcessDeath(bytes, stalePickerState = true)
        await { controller.get().studio.screen.value.message == "影片已儲存。" }

        assertArrayEquals(bytes, target.readBytes())
        assertFalse(receipt.exists())
        assertFalse(hasPersistedRead())
        assertEquals(Intent.ACTION_CREATE_DOCUMENT, launch(prepared()).intent.action)
    }

    @Test fun aColdStartWarnsAboutAPartialDocumentAndPreservesItsBytes() {
        val partial = bytes.copyOf(1024)
        val receipt = simulateProcessDeath(partial)
        awaitRecoveryWarning()

        assertArrayEquals(partial, target.readBytes())
        assertTrue(receipt.exists())
    }

    @Test fun aColdStartPreservesAChangedDocumentEvenWhenItsLengthMatches() {
        val changed = bytes.copyOf().apply { this[lastIndex] = 99 }
        simulateProcessDeath(changed)
        awaitRecoveryWarning()

        assertArrayEquals(changed, target.readBytes())
        assertNull(controller.get().studio.screen.value.message)
    }

    @Test fun aColdStartWarnsWhenThePreviousDocumentGrantIsGone() {
        simulateProcessDeath(bytes, grant = false)
        awaitRecoveryWarning()

        assertArrayEquals(bytes, target.readBytes())
        assertNull(controller.get().studio.screen.value.message)
    }

    @Test fun aColdStartUnderAnotherAccountDoesNotInspectThePreviousDocument() {
        simulateProcessDeath(bytes, login = session("8"))
        awaitRecoveryWarning()

        assertArrayEquals(bytes, target.readBytes())
        assertNull(controller.get().studio.screen.value.message)
    }

    // Capture the live, durable pre-write state, then recreate a cold launch with that state.
    private fun simulateProcessDeath(
        contents: ByteArray, grant: Boolean = true, login: CraftSession = owner, stalePickerState: Boolean = false,
    ): File {
        val source = prepared()
        val receipt = File(app.noBackupFilesDir, "highlight-document-export")
        var journal: ByteArray? = null
        shadowOf(app.contentResolver).registerOutputStream(document, object : OutputStream() {
            override fun write(value: Int) = error("Expected a block write")

            override fun write(data: ByteArray, offset: Int, length: Int) {
                if (journal == null) {
                    check(hasPersistedRead())
                    check(app.contentResolver.persistedUriPermissions.none { it.uri == document && it.isWritePermission })
                    journal = receipt.readBytes()
                }
                target.appendBytes(data.copyOfRange(offset, offset + length))
            }
        })
        val request = launch(source)
        val staleState = Bundle()
        if (stalePickerState) controller.get().saver.saveState(staleState)
        deliver(request)
        await { controller.get().studio.screen.value.message == "影片已儲存。" ||
            controller.get().studio.screen.value.error != null }
        val recorded = requireNotNull(journal) { "No durable receipt existed before writing" }
        assertFalse(receipt.exists())
        assertFalse(hasPersistedRead())
        controller.pause().stop().destroy()
        sessions.save(login)
        check(source.parentFile!!.mkdirs())
        source.writeBytes(bytes)
        target.writeBytes(contents)
        receipt.writeBytes(recorded)
        if (grant) app.contentResolver.takePersistableUriPermission(document, Intent.FLAG_GRANT_READ_URI_PERMISSION)
        if (!grant || login.userId != owner.userId) {
            shadowOf(app.contentResolver).registerInputStreamSupplier(document) {
                throw AssertionError("Recovery read a document without its original account and grant")
            }
        }
        controller = Robolectric.buildActivity(SaverActivity::class.java).setup(staleState)
        return receipt
    }

    private fun hasPersistedRead(): Boolean = app.contentResolver.persistedUriPermissions.any {
        it.uri == document && it.isReadPermission
    }

    private fun awaitRecoveryWarning() = await {
        controller.get().studio.screen.value.error?.contains("上次儲存中斷") == true
    }

    private fun session(id: String) = CraftSession(
        "https://127.0.0.1:1", id.repeat(32), "tester", "Tester", "fixture", "fixture", Long.MAX_VALUE,
    )

    private fun prepared() = File(app.cacheDir, "shared-highlights/${UUID.randomUUID()}/highlight.mp4").apply {
        check(parentFile!!.mkdirs())
        writeBytes(bytes)
    }

    private fun launch(file: File): IntentForResult {
        controller.get().saver.launch(file, "復成・所選精華.mp4", owner)
        return requireNotNull(shadowOf(controller.get()).nextStartedActivityForResult)
    }

    private fun deliver(request: IntentForResult, uri: Uri = document) {
        val result = Intent().setData(uri)
        assertTrue(controller.get().activityResultRegistry.dispatchResult(request.requestCode, Activity.RESULT_OK, result))
    }

    private fun recreate(session: CraftSession = owner) {
        val state = Bundle()
        controller.pause().saveInstanceState(state).stop().destroy()
        sessions.save(session)
        controller = Robolectric.buildActivity(SaverActivity::class.java).setup(state)
    }

    private fun await(condition: () -> Boolean) {
        val deadline = System.nanoTime() + 5_000_000_000L
        while (!condition() && System.nanoTime() < deadline) {
            shadowOf(Looper.getMainLooper()).idle()
            Thread.sleep(10)
        }
        assertTrue("Timed out waiting for save state", condition())
    }

    class SaverActivity : ComponentActivity() {
        internal val studio: StudioModel by viewModels {
            viewModelFactory { initializer { StudioModel(application) } }
        }
        internal lateinit var saver: HighlightDocumentSaver

        override fun onCreate(savedInstanceState: Bundle?) {
            super.onCreate(savedInstanceState)
            saver = HighlightDocumentSaver(this, studio)
            saver.restore(savedInstanceState)
        }

        override fun onSaveInstanceState(outState: Bundle) {
            saver.saveState(outState)
            super.onSaveInstanceState(outState)
        }
    }

    class SaveProvider : ContentProvider() {
        override fun onCreate() = true

        override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor =
            ParcelFileDescriptor.open(file(uri), ParcelFileDescriptor.parseMode(mode))

        override fun call(method: String, arg: String?, extras: Bundle?): Bundle? {
            if (method != "android:deleteDocument") return super.call(method, arg, extras)
            @Suppress("DEPRECATION")
            val uri = requireNotNull(extras?.getParcelable<Uri>("uri"))
            check(file(uri).delete())
            return Bundle()
        }

        private fun file(uri: Uri) = File(requireNotNull(context).cacheDir, DocumentsContract.getDocumentId(uri))
        override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?) = error("Unexpected delete")
        override fun getType(uri: Uri) = "video/mp4"
        override fun insert(uri: Uri, values: ContentValues?): Uri? = error("Unexpected insert")
        override fun query(uri: Uri, projection: Array<out String>?, selection: String?,
                           selectionArgs: Array<out String>?, sortOrder: String?): Cursor? = error("Unexpected query")
        override fun update(uri: Uri, values: ContentValues?, selection: String?,
                            selectionArgs: Array<out String>?) = error("Unexpected update")
    }

    private companion object {
        const val AUTHORITY = "me.momonong.highlightcraft.tests.documents"
    }
}
