package me.momonong.highlightcraft

import com.google.gson.JsonParser
import android.app.Application
import android.content.Intent
import androidx.test.core.app.ApplicationProvider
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
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk=[28], application=Application::class)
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

        val sent = mutableListOf<Long>()
        val initial = api.transferEndpoint(owner, ApiCancellation()) { sent += it }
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
        assertTrue(sent.any { it in 1L until chunkSize })
        assertEquals(chunkSize, sent.last())
        val uploadId = checkNotNull(saved.uploadId)
        assertEquals(TransferOffset(source.length(), chunkSize), initial.inspect(uploadId))

        val foreign = api.transferEndpoint(other, ApiCancellation())
        val deniedHead = assertThrows(CraftApiException::class.java) { foreign.inspect(uploadId) }
        assertEquals(404, deniedHead.statusCode)

        val resumedApi = CraftApi(base, allowLoopbackHttp = true)
        sent.clear()
        val resumed = resumedApi.transferEndpoint(resumedApi.me(owner), ApiCancellation()) { sent += it }
        val offsets = mutableListOf<Long>()
        TransferEngine(resumed).run(saved.copy(status = TransferStatus.PAUSED), source) {
            assertEquals(uploadId, it.uploadId)
            offsets += it.offset
            saved = it
        }
        assertEquals(chunkSize, offsets[1])
        assertEquals(chunkSize, sent.first())
        assertTrue(sent.zipWithNext().all { (a, b) -> b >= a })
        assertEquals(source.length(), sent.last())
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
        val prefix = resumedApi.thumbnailBlock(owner, job.id, reel, 0, null, ApiCancellation())
        assertEquals(source.length(), prefix.size)
        assertEquals(THUMBNAIL_BLOCK_BYTES, prefix.data.size)
        assertEquals("ftyp", String(prefix.data, 4, 4, Charsets.US_ASCII))
        val tail = resumedApi.thumbnailBlock(owner, job.id, reel, source.length() - 32, prefix.etag, ApiCancellation())
        assertEquals(32, tail.data.size)
        val deniedFrame = assertThrows(CraftApiException::class.java) {
            resumedApi.thumbnailBlock(other, job.id, reel, 0, null, ApiCancellation())
        }
        assertEquals(404, deniedFrame.statusCode)
        val preview = File(fixtureFile.parentFile, "verified-reel.mp4")
        resumedApi.downloadPreview(owner, job.id, reel, preview)
        assertTrue(source.readBytes().contentEquals(preview.readBytes()))
        val points = job.videos.filter { it.kind == HighlightKind.Point }
        assertEquals(listOf(job.id), resumedApi.jobsPage(owner, limit = 1).jobs.map { it.id })
        assertTrue(resumedApi.jobsPage(owner, limit = 1, offset = 1).jobs.isEmpty())
        assertEquals(listOf(1, 2, 3), points.map { it.number })
        assertEquals(listOf(0.0, 0.33, 0.67), points.map { it.start })
        val bytes = points.map { point ->
            val file = File(fixtureFile.parentFile, point.filename)
            resumedApi.downloadPreview(owner, job.id, point.filename, file)
            file.readBytes().also { assertEquals("ftyp", String(it, 4, 4, Charsets.US_ASCII)) }
        }
        assertTrue(!bytes.first().contentEquals(bytes.last()))
        assertTrue(!bytes.first().contentEquals(preview.readBytes()))
        val app = ApplicationProvider.getApplicationContext<Application>()
        app.contentResolver.acquireContentProviderClient("${app.packageName}.highlights")!!.close()
        val chosen = listOf(points.last(), points.first())
        val share = prepareHighlightShare(app, job.filename, chosen) { destination ->
            resumedApi.downloadHighlights(owner, job.id, chosen.map { it.filename }, destination)
        }
        try {
            @Suppress("DEPRECATION")
            val send = requireNotNull(share.chooser.getParcelableExtra<Intent>(Intent.EXTRA_INTENT))
            assertEquals(Intent.ACTION_SEND, send.action)
            val attachment = requireNotNull(send.clipData)
            assertEquals(1, attachment.itemCount)
            val combined = app.contentResolver.openInputStream(attachment.getItemAt(0).uri)!!.use { it.readBytes() }
            assertEquals("ftyp", String(combined, 4, 4, Charsets.US_ASCII))
            assertTrue((bytes + listOf(preview.readBytes())).none { it.contentEquals(combined) })
            assertTrue(combined.contentEquals(share.file.readBytes()))
            File(fixtureFile.parentFile, "verified-selected.mp4").writeBytes(combined)
        } finally { share.discard() }
        val otherPreview = File(fixtureFile.parentFile, "foreign-reel.mp4")
        val deniedPreview = assertThrows(CraftApiException::class.java) {
            resumedApi.downloadPreview(other, job.id, reel, otherPreview)
        }
        assertEquals(404, deniedPreview.statusCode)
        assertEquals(404, assertThrows(CraftApiException::class.java) {
            resumedApi.downloadHighlights(other, job.id, chosen.map { it.filename }, otherPreview)
        }.statusCode)
        assertTrue(!otherPreview.exists())
        assertTrue(resumedApi.recentJobs(other).isEmpty())

        assertEquals(1, job.candidateCount)
        val draft = resumedApi.cuts(owner, job.id, null, ApiCancellation())
        val candidate = draft.clips.single()
        assertEquals("pending", candidate.decision)
        assertEquals("低於模型門檻", candidate.reason)
        val window = candidate.preview(draft)
        val excerpt = File(fixtureFile.parentFile, "verified-preview.mp4")
        resumedApi.downloadCut(owner, job.id, window, excerpt, ApiCancellation()) { _, _ -> }
        assertEquals("ftyp", String(excerpt.readBytes(), 4, 4, Charsets.US_ASCII))
        val change = CutEdit(draft, candidate.id, 100, 800, "keep")
        val edited = resumedApi.cuts(owner, job.id, change, ApiCancellation())
        assertEquals(100, edited.clips.single().start)
        assertEquals(edited, resumedApi.cuts(owner, job.id, null, ApiCancellation()))
        assertEquals(404, assertThrows(CraftApiException::class.java) {
            resumedApi.cuts(other, job.id, null, ApiCancellation())
        }.statusCode)
        assertEquals(409, assertThrows(CraftApiException::class.java) {
            resumedApi.confirmCuts(owner, job.id, draft, ApiCancellation())
        }.statusCode)
        resumedApi.confirmCuts(owner, job.id, edited, ApiCancellation())
        val finishBy = System.nanoTime() + TimeUnit.SECONDS.toNanos(20)
        var made = resumedApi.recentJobs(owner).single()
        while (made.status in listOf("queued", "processing") && System.nanoTime() < finishBy) {
            Thread.sleep(80)
            made = resumedApi.recentJobs(owner).single()
        }
        assertEquals("completed", made.status)
        assertEquals(edited.revision, made.renderedRevision)
        assertEquals(0.1, made.videos.single { it.kind == HighlightKind.Point }.start)
        assertEquals(edited, resumedApi.cuts(owner, job.id, null, ApiCancellation()))

        // Use a test key to exercise the Android wire format against real FastAPI.
        // Only a device can validate the Android Keystore biometric ceremony itself.
        val pair = java.security.KeyPairGenerator.getInstance("EC").run {
            initialize(java.security.spec.ECGenParameterSpec("secp256r1"))
            generateKeyPair()
        }
        val publicKey = java.util.Base64.getEncoder().encodeToString(pair.public.encoded)
        fun sign(request: PhoneChallenge) = request.sign(
            java.security.Signature.getInstance("SHA256withECDSA").apply { initSign(pair.private) }
        )
        val upgrade = resumedApi.beginPhone(publicKey, linked = false, existing = owner)
        assertEquals(null, upgrade.approval)
        val enrolled = resumedApi.finishPhone(upgrade, sign(upgrade))
        assertEquals(owner.userId, enrolled.userId)
        val login = resumedApi.beginPhone(publicKey, linked = true, existing = null)
        val signature = sign(login)
        val fresh = resumedApi.finishPhone(login, signature)
        assertEquals(owner.userId, fresh.userId)
        assertTrue(resumedApi.recentJobs(fresh).any { it.id == jobId })
        assertEquals(401, assertThrows(CraftApiException::class.java) {
            resumedApi.finishPhone(login, signature)
        }.statusCode)
        resumedApi.logout(fresh)
        val revoked = resumedApi.beginPhone(publicKey, linked = true, existing = null)
        assertEquals(403, assertThrows(CraftApiException::class.java) {
            resumedApi.finishPhone(revoked, sign(revoked))
        }.statusCode)
    }
}
