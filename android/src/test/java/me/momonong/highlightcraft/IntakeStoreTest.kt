package me.momonong.highlightcraft

import java.io.IOException
import java.io.InputStream
import java.util.UUID
import java.util.concurrent.CancellationException
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class IntakeStoreTest {
    @get:Rule val temporary = TemporaryFolder()

    @Test fun `replaying the same ID restores bytes without reading the provider again`() {
        val directory = temporary.newFolder()
        val id = UUID.randomUUID().toString()
        val draft = IntakeStore(directory).add(id, { video(byteArrayOf(1, 2, 3)) })

        val restored = IntakeStore(directory).add(id, { error("Should reuse staged bytes") })

        assertEquals(draft, restored)
        assertArrayEquals(byteArrayOf(1, 2, 3), restored.file.readBytes())
        assertEquals(3L, restored.sizeBytes)
    }

    @Test fun `different same name videos keep separate bytes`() {
        val store = IntakeStore(temporary.newFolder())
        val first = store.add(UUID.randomUUID().toString(), { video(byteArrayOf(1)) })
        val second = store.add(UUID.randomUUID().toString(), { video(byteArrayOf(2)) })

        assertEquals(first.displayName, second.displayName)
        assertEquals(setOf(first, second), store.restore().toSet())
        assertArrayEquals(byteArrayOf(1), first.file.readBytes())
        assertArrayEquals(byteArrayOf(2), second.file.readBytes())
    }

    @Test fun `a provider read failure leaves no draft and allows retry`() {
        val directory = temporary.newFolder()
        val store = IntakeStore(directory)
        val id = UUID.randomUUID().toString()

        assertThrows(IOException::class.java) {
            store.add(id, {
                IntakeInput("match.mp4", "video/mp4", null) {
                    object : InputStream() {
                        private var read = false
                        override fun read(): Int {
                            if (read) throw IOException("Provider disconnected")
                            read = true
                            return 1
                        }
                    }
                }
            })
        }

        assertEquals(emptyList<IntakeDraft>(), IntakeStore(directory).restore())
        assertFalse(directory.resolve(id).exists())
        assertEquals(2L, store.add(id, { video(byteArrayOf(5, 6)) }).sizeBytes)
    }

    @Test fun `truncated input with a declared size is discarded`() {
        val directory = temporary.newFolder()
        val store = IntakeStore(directory)
        val id = UUID.randomUUID().toString()

        val failure = assertThrows(IntakeException::class.java) {
            store.add(id, { IntakeInput("match.mp4", "video/mp4", 3L) { byteArrayOf(1).inputStream() } })
        }

        assertEquals(IntakeFailure.INCOMPLETE_COPY, failure.reason)
        assertFalse(directory.resolve(id).exists())
    }

    @Test fun `cancelled input leaves no staged payload`() {
        val directory = temporary.newFolder()
        val id = UUID.randomUUID().toString()
        val store = IntakeStore(directory)
        var copied = false

        assertThrows(CancellationException::class.java) {
            store.add(id, { video(byteArrayOf(1, 2, 3)) },
                checkActive = { if (copied) throw CancellationException() },
                onProgress = { bytes, _ -> copied = bytes > 0L },
            )
        }

        assertFalse(directory.resolve(id).exists())
        assertEquals(emptyList<IntakeDraft>(), store.restore())
    }

    @Test fun `restore removes a copy interrupted before metadata commit`() {
        val directory = temporary.newFolder()
        val unfinished = directory.resolve(UUID.randomUUID().toString()).apply { mkdir() }
        unfinished.resolve("source").writeBytes(byteArrayOf(1))

        assertEquals(emptyList<IntakeDraft>(), IntakeStore(directory).restore())
        assertFalse(unfinished.exists())
    }

    @Test fun `handoff hides the draft without moving the transfer source`() {
        val directory = temporary.newFolder()
        val store = IntakeStore(directory)
        val id = UUID.randomUUID().toString()
        val draft = store.add(id, { video(byteArrayOf(1, 2, 3)) })

        store.prepareHandoff(id)
        store.markHandedOff(id)

        val restored = IntakeStore(directory)
        assertEquals(emptyList<IntakeDraft>(), restored.restore())
        assertNull(restored.readyDraft(id))
        assertArrayEquals(byteArrayOf(1, 2, 3), draft.file.readBytes())
        assertFalse(restored.delete(id))
        restored.releaseHandedOff(id)
        assertFalse(draft.file.exists())
        val replay = assertThrows(IntakeException::class.java) {
            restored.add(id, { error("Should not reopen a handed-off URI") })
        }
        assertEquals(IntakeFailure.ALREADY_HANDED_OFF, replay.reason)
    }

    @Test fun `discard removes staged bytes and prevents replay`() {
        val directory = temporary.newFolder()
        val store = IntakeStore(directory)
        val id = UUID.randomUUID().toString()
        val draft = store.add(id, { video(byteArrayOf(1, 2, 3)) })

        store.delete(id)

        val restored = IntakeStore(directory)
        assertFalse(draft.file.exists())
        assertEquals(emptyList<IntakeDraft>(), restored.restore())
        val replay = assertThrows(IntakeException::class.java) {
            restored.add(id, { error("Should not reopen a discarded URI") })
        }
        assertEquals(IntakeFailure.DISCARDED, replay.reason)
    }

    @Test fun `impossible reported size is rejected before opening the input`() {
        val directory = temporary.newFolder()
        val store = IntakeStore(directory)

        val failure = assertThrows(IntakeException::class.java) {
            store.add(UUID.randomUUID().toString(), {
                IntakeInput("match.mp4", "video/mp4", Long.MAX_VALUE) { error("Must check space before read") }
            })
        }

        assertEquals(IntakeFailure.INSUFFICIENT_SPACE, failure.reason)
    }

    @Test fun `a selected file stays private to its account after reopening the store`() {
        val directory = temporary.newFolder()
        val id = UUID.randomUUID().toString()
        val draft = IntakeStore(directory).add(id, { video(byteArrayOf(1, 2, 3)) }, ownerKey = "first")
        val restored = IntakeStore(directory)

        assertEquals(listOf(draft), restored.restore("first"))
        assertEquals(emptyList<IntakeDraft>(), restored.restore("second"))
        assertEquals(emptyList<IntakeDraft>(), restored.restore())
        assertNull(restored.readyDraft(id, "second"))
        assertFalse(restored.delete(id, "second"))
        val belongsToOther = assertThrows(IntakeException::class.java) {
            restored.add(id, { error("Must not open a different account's draft") }, ownerKey = "second")
        }
        assertEquals(IntakeFailure.NOT_OWNER, belongsToOther.reason)
    }

    @Test fun `sign in claims unassigned drafts once`() {
        val directory = temporary.newFolder()
        val store = IntakeStore(directory)
        val id = UUID.randomUUID().toString()
        val draft = store.add(id, { video(byteArrayOf(1, 2, 3)) })

        store.claimUnassigned("first")
        IntakeStore(directory).claimUnassigned("second")

        assertEquals(listOf(draft), IntakeStore(directory).restore("first"))
        assertEquals(emptyList<IntakeDraft>(), IntakeStore(directory).restore("second"))
        assertEquals(emptyList<IntakeDraft>(), IntakeStore(directory).restore())
    }

    @Test fun `a queued transfer survives a process interruption before the handoff marker`() {
        val directory = temporary.newFolder()
        val id = UUID.randomUUID().toString()
        val store = IntakeStore(directory)
        val draft = store.add(id, { video(byteArrayOf(1, 2, 3)) }, ownerKey = "first")
        store.prepareHandoff(id)

        val restored = IntakeStore(directory)
        assertFalse(restored.delete(id, "first"))
        restored.reconcileHandoffs("first") { setOf(id) }

        assertEquals(emptyList<IntakeDraft>(), restored.restore("first"))
        assertArrayEquals(byteArrayOf(1, 2, 3), draft.file.readBytes())
    }

    @Test fun `a handoff interrupted before enqueue becomes an editable draft again`() {
        val directory = temporary.newFolder()
        val id = UUID.randomUUID().toString()
        val store = IntakeStore(directory)
        val draft = store.add(id, { video(byteArrayOf(1, 2, 3)) }, ownerKey = "first")
        store.prepareHandoff(id)

        val restored = IntakeStore(directory)
        restored.reconcileHandoffs("second") { error("Must not inspect another account's transfer queue") }
        assertFalse(restored.delete(id, "first"))
        restored.reconcileHandoffs("first") { emptySet() }

        assertEquals(listOf(draft), restored.restore("first"))
        restored.delete(id, "first")
        assertFalse(draft.file.exists())
    }

    private fun video(bytes: ByteArray) = IntakeInput("match.mp4", "video/mp4", bytes.size.toLong()) {
        bytes.inputStream()
    }
}
