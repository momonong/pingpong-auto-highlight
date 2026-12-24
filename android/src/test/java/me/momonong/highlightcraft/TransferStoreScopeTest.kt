package me.momonong.highlightcraft

import java.io.File
import java.io.IOException
import java.util.UUID
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28])
class TransferStoreScopeTest {
    private val account = session("https://craft.example/workspace", "a".repeat(32))

    @Test fun persistsAnIntakeHandoffOnlyForTheOriginalWorkspaceAndAccount() {
        val context = RuntimeEnvironment.getApplication()
        val id = UUID.randomUUID().toString()
        val source = File(context.noBackupFilesDir, "intake/$id/source").apply {
            check(parentFile?.mkdirs() == true)
            writeText("file owned by account A")
        }
        val store = TransferStore(context)
        val accepted = store.enqueue(account, source, "match.mp4", "video/mp4", id)
        assertEquals(id, accepted.id)

        val restored = TransferStore(context)
        assertEquals(listOf(id), restored.list(account).map { it.id })
        assertEquals(accepted, restored.enqueue(account, source, "match.mp4", "video/mp4", id))

        val otherUser = session(account.base, "b".repeat(32))
        val otherWorkspace = session("https://craft.example/another-workspace", account.userId)
        for (other in listOf(otherUser, otherWorkspace)) {
            assertTrue(restored.list(other).isEmpty())
            assertThrows(IllegalArgumentException::class.java) {
                restored.enqueue(other, source, "match.mp4", "video/mp4", id)
            }
        }
    }

    @Test fun inFlightBytesNeverBecomeAResumeCheckpoint() {
        val context = RuntimeEnvironment.getApplication()
        val store = TransferStore(context)
        val intake = IntakeStore(context.noBackupFilesDir.resolve("intake"))
        val source = context.cacheDir.resolve("partial.mp4").apply { writeText("0123456789") }
        val id = queuedDraft(intake, store, source).id
        val run = checkNotNull(store.reserveRun(account, id))
        try {
            val item = checkNotNull(store.findCheckpoint(account, id))
            store.update(account, item.copy(status = TransferStatus.RUNNING, offset = 4L))
            TransferRuns.report(run, UploadProgress(7L, 3L))
            val display = transferFilm(store.list(account).single(), false, TransferRuns.progress.value[id])
            assertEquals(0.7f, display.fraction!!, 0.001f)
            assertTrue(display.context.contains("已確認 4 B"))
            assertTrue(display.context.contains("3 B/s"))
            assertEquals(4L, store.findCheckpoint(account, id)!!.offset)
            run.cancel()
            TransferRuns.report(run, UploadProgress(10L, null))
            assertEquals(7L, TransferRuns.progress.value[id]?.sent)
        } finally {
            TransferRuns.release(run)
        }
        assertNull(TransferRuns.progress.value[id])
        val paused = store.list(account).single()
        assertEquals(TransferStatus.PAUSED, paused.status)
        assertEquals(4L, paused.offset)
    }

    @Test fun rejectsAFilenameAliasedToAnotherIntakeId() {
        val context = RuntimeEnvironment.getApplication()
        val wrongId = UUID.randomUUID().toString()
        val source = File(context.noBackupFilesDir, "intake/$wrongId/source").apply {
            check(parentFile?.mkdirs() == true)
            writeText("wrong source")
        }
        assertThrows(IllegalArgumentException::class.java) {
            TransferStore(context).enqueue(account, source, "match.mp4", "video/mp4", UUID.randomUUID().toString())
        }
    }

    @Test fun discardingAnOwnedTransferReleasesOnlyItsSnapshotAndBlocksReplay() {
        val context = RuntimeEnvironment.getApplication()
        val store = TransferStore(context)
        val intake = IntakeStore(context.noBackupFilesDir.resolve("intake"))
        val original = context.cacheDir.resolve("album.mp4").apply { writeText("original in the album") }
        val draft = queuedDraft(intake, store, original)

        val other = session(account.base, "b".repeat(32))
        assertFalse(runBlocking { store.discardLocal(other, draft.id) })
        assertTrue(draft.file.isFile)

        assertTrue(runBlocking { store.discardLocal(account, draft.id) })
        assertFalse(draft.file.exists())
        assertEquals("original in the album", original.readText())
        assertTrue(store.list(account).isEmpty())
        assertNull(store.reserveRun(account, draft.id))
        assertEquals(IntakeFailure.ALREADY_HANDED_OFF, assertThrows(IntakeException::class.java) {
            intake.add(draft.id, { error("Replay must not reopen the original source") }, ownerKey())
        }.reason)
    }

    @Test fun aReservationKeepsTheSnapshotUntilTheActiveTransferQuits() {
        val context = RuntimeEnvironment.getApplication()
        val store = TransferStore(context)
        val intake = IntakeStore(context.noBackupFilesDir.resolve("intake"))
        val original = context.cacheDir.resolve("album.mp4").apply { writeText("original in the album") }
        val draft = queuedDraft(intake, store, original)

        val reservation = store.reserveRun(account, draft.id)
        assertNotNull(reservation)
        try {
            assertFalse(runBlocking { store.discardLocal(account, draft.id) })
            assertTrue(draft.file.isFile)
        } finally {
            TransferRuns.release(checkNotNull(reservation))
        }
        assertTrue(runBlocking { store.discardLocal(account, draft.id) })
    }

    @Test fun reconcilesADiscardAfterCleanupWasInterrupted() {
        val context = RuntimeEnvironment.getApplication()
        val store = TransferStore(context)
        val intake = IntakeStore(context.noBackupFilesDir.resolve("intake"))
        val original = context.cacheDir.resolve("album.mp4").apply { writeText("original in the album") }
        val draft = queuedDraft(intake, store, original)
        assertTrue(draft.file.delete())
        assertTrue(draft.file.mkdir())
        val blocker = draft.file.resolve("blocks-cleanup").apply { writeText("fixture") }

        assertThrows(IOException::class.java) { runBlocking { store.discardLocal(account, draft.id) } }
        val restored = TransferStore(context)
        assertEquals(TransferStatus.DISCARD_PENDING, restored.list(account).single().status)
        assertNull(restored.reserveRun(account, draft.id))
        assertTrue(blocker.delete())

        runBlocking { restored.recoverLocalDiscards(account) }
        assertFalse(draft.file.exists())
        assertTrue(restored.list(account).isEmpty())
        assertTrue(runBlocking { restored.discardLocal(account, draft.id) })
    }

    private fun queuedDraft(intake: IntakeStore, store: TransferStore, original: File): IntakeDraft {
        val id = UUID.randomUUID().toString()
        val draft = intake.add(
            id,
            { IntakeInput("album.mp4", "video/mp4", original.length()) { original.inputStream() } },
            ownerKey(),
        )
        intake.prepareHandoff(id)
        store.enqueue(account, draft.file, draft.displayName, draft.mimeType, id)
        intake.markHandedOff(id)
        return draft
    }

    private fun ownerKey() = "${account.base}\n${account.userId}"

    private fun session(base: String, userId: String) = CraftSession(
        base = base,
        userId = userId,
        username = "test",
        displayName = "Test Account",
        cookieName = "test_session",
        cookieValue = "synthetic",
        expiresAt = Long.MAX_VALUE,
    )
}
