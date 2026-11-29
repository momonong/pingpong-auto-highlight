package me.momonong.highlightcraft

import java.io.IOException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class TransferEngineTest {
    @get:Rule val files = TemporaryFolder()
    private val uploadId = "f0e9729e64b7491299dcaa8db66b44ea"
    private val jobId = "6a9304b6387643358f3d81b67d30515e"

    @Test fun persistsAnUncertainCreateBeforeSendingItAndDoesNotReplayIt() {
        val source = files.newFile().apply { writeText("01234567") }
        var snapshot = transfer()
        var createCalls = 0
        val server = object : FixtureEndpoint() {
            override fun create(item: TransferItem): String {
                assertEquals(TransferStatus.CREATE_UNCERTAIN, snapshot.status)
                createCalls++
                throw IOException("create response lost")
            }
        }
        val engine = TransferEngine(server)
        assertThrows(IOException::class.java) { engine.run(snapshot, source) { snapshot = it } }
        assertEquals(TransferStatus.CREATE_UNCERTAIN, snapshot.status)
        assertThrows(IOException::class.java) { engine.run(snapshot, source) { snapshot = it } }
        assertEquals(1, createCalls)
    }

    @Test fun resumesExistingIdFromServerOffsetAndRecoversFinalPatchResponseLoss() {
        val source = files.newFile().apply { writeText("01234567") }
        var snapshot = transfer(uploadId = uploadId, offset = 1L)
        var acceptedBytes = 3L
        val server = object : FixtureEndpoint() {
            override fun inspect(id: String): TransferOffset {
                assertEquals(uploadId, id)
                return TransferOffset(8, acceptedBytes)
            }

            override fun patch(id: String, offset: Long, bytes: ByteArray): TransferPatch {
                assertEquals(uploadId, id)
                assertEquals(3L, offset)
                assertEquals("34567", bytes.decodeToString())
                acceptedBytes += bytes.size
                throw IOException("PATCH response lost after commit")
            }

            override fun completedJob(id: String, size: Long): String {
                assertEquals(uploadId, id)
                assertEquals(8L, size)
                assertEquals(8L, acceptedBytes)
                return jobId
            }
        }
        TransferEngine(server).run(snapshot, source) { snapshot = it }
        assertEquals(8L, snapshot.offset)
        assertEquals(jobId, snapshot.jobId)
        assertEquals(TransferStatus.COMPLETED, snapshot.status)
    }

    @Test fun keepsTheOriginalUploadWhenItsServerLengthDoesNotMatch() {
        val source = files.newFile().apply { writeText("01234567") }
        var snapshot = transfer(uploadId = uploadId)
        val server = object : FixtureEndpoint() {
            override fun inspect(id: String) = TransferOffset(9, 0)
        }
        assertThrows(IOException::class.java) {
            TransferEngine(server).run(snapshot, source) { snapshot = it }
        }
        assertEquals(uploadId, snapshot.uploadId)
        assertEquals(0L, snapshot.offset)
    }

    private fun transfer(uploadId: String? = null, offset: Long = 0) = TransferItem(
        id = "5befb4b7-a51b-435f-a2cf-eca5d2230c51",
        base = "https://craft.example",
        userId = "user-a",
        filename = "sample.mp4",
        mimeType = "video/mp4",
        size = 8,
        uploadId = uploadId,
        offset = offset,
    )

    private open class FixtureEndpoint : TransferEndpoint {
        override fun chunkSize(size: Long) = 8
        override fun create(item: TransferItem): String = error("Unexpected create")
        override fun inspect(id: String): TransferOffset = error("Unexpected HEAD")
        override fun patch(id: String, offset: Long, bytes: ByteArray): TransferPatch = error("Unexpected PATCH")
        override fun completedJob(id: String, size: Long): String = error("Unexpected job lookup")
    }
}
