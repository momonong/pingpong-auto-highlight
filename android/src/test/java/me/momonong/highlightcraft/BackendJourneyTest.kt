package me.momonong.highlightcraft

import com.google.gson.JsonParser
import java.io.File
import java.io.IOException
import java.util.UUID
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

class BackendJourneyTest {
    @Test fun resumesAcrossRealConnectionLossAndKeepsUploadsAndJobsScopedToTheirOwner() {
        val server = System.getProperty("HIGHLIGHTCRAFT_TEST_SERVER")
        assumeTrue("Run through android/verify_backend.py", !server.isNullOrBlank())
        val base = checkNotNull(server)
        require(Regex("http://127\\.0\\.0\\.1:[0-9]+/highlightcraft").matches(base))
        val fixtureFile = File(checkNotNull(System.getenv("HIGHLIGHTCRAFT_TEST_ACCOUNTS")))
        val fixture = fixtureFile.reader().use { JsonParser.parseReader(it).asJsonObject }
        val source = File(fixtureFile.parentFile, fixture.get("media").asString)
        check(source.isFile)

        val api = CraftApi(base, allowLoopbackHttp = true)
        val owner = api.login("fixture-owner", fixture.get("owner").asString)
        val other = api.login("fixture-other", fixture.get("other").asString)
        assertNotEquals(owner.userId, other.userId)
        assertEquals(owner.userId, api.me(owner).userId)
        assertEquals(other.userId, api.me(other).userId)
        assertTrue(api.recentJobs(owner).isEmpty())
        assertTrue(api.recentJobs(other).isEmpty())

        val initial = api.transferEndpoint(owner, ApiCancellation())
        val chunkSize = initial.chunkSize(source.length())
        assertTrue("Fixture must span at least three PATCH requests", source.length() > 2L * chunkSize)
        var saved = TransferItem(
            id = UUID.randomUUID().toString(),
            base = api.base,
            userId = owner.userId,
            filename = source.name,
            mimeType = "video/mp4",
            size = source.length(),
            sourceModifiedAt = source.lastModified(),
        )
        assertThrows(IOException::class.java) {
            TransferEngine(initial).run(saved, source) { saved = it }
        }
        assertEquals(0L, saved.offset)
        val uploadId = checkNotNull(saved.uploadId)
        assertEquals(TransferOffset(source.length(), chunkSize.toLong()), initial.inspect(uploadId))

        val foreign = api.transferEndpoint(other, ApiCancellation())
        val deniedHead = assertThrows(CraftApiException::class.java) { foreign.inspect(uploadId) }
        assertEquals(404, deniedHead.statusCode)

        val resumedApi = CraftApi(base, allowLoopbackHttp = true)
        val resumed = resumedApi.transferEndpoint(resumedApi.me(owner), ApiCancellation())
        val offsets = mutableListOf<Long>()
        TransferEngine(resumed).run(saved.copy(status = TransferStatus.PAUSED), source) {
            assertEquals(uploadId, it.uploadId)
            offsets += it.offset
            saved = it
        }
        assertEquals(chunkSize.toLong(), offsets[1])
        assertEquals(TransferStatus.COMPLETED, saved.status)
        assertEquals(source.length(), saved.offset)
        val jobId = checkNotNull(saved.jobId)
        assertEquals(jobId, resumed.completedJob(uploadId, source.length()))
        val deniedGet = assertThrows(CraftApiException::class.java) {
            foreign.completedJob(uploadId, source.length())
        }
        assertEquals(404, deniedGet.statusCode)

        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
        var jobs = resumedApi.recentJobs(owner)
        while (jobs.singleOrNull()?.status in listOf("queued", "processing") &&
            System.nanoTime() < deadline
        ) {
            Thread.sleep(50)
            jobs = resumedApi.recentJobs(owner)
        }
        val job = jobs.single()
        assertEquals(jobId, job.id)
        assertEquals(source.name, job.filename)
        assertEquals("completed", job.status)
        val reel = requireNotNull(job.previewFilename)
        val preview = File(fixtureFile.parentFile, "verified-reel.mp4")
        resumedApi.downloadPreview(owner, job.id, reel, preview)
        assertTrue(source.readBytes().contentEquals(preview.readBytes()))
        val otherPreview = File(fixtureFile.parentFile, "foreign-reel.mp4")
        val deniedPreview = assertThrows(CraftApiException::class.java) {
            resumedApi.downloadPreview(other, job.id, reel, otherPreview)
        }
        assertEquals(404, deniedPreview.statusCode)
        assertTrue(!otherPreview.exists())
        assertTrue(resumedApi.recentJobs(other).isEmpty())
    }
}
