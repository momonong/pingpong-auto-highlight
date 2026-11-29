package me.momonong.highlightcraft

import java.io.IOException
import java.net.InetAddress
import java.net.ServerSocket
import java.nio.file.Files
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class ApiTransferBoundaryTest {
    private val workspace = ApiWorkspace("https://Craft.example:443/pingpong-highlight/")
    private val uploadId = "f0e9729e64b7491299dcaa8db66b44ea"

    @Test fun refreshRereadsOlderLoadedPagesAndReplacesChangedJobs() {
        val recent = CraftJob("a", "recent.mp4", "completed", 1.0, null, null)
        val old = CraftJob("b", "old.mp4", "processing", 0.5, null, null)
        var olderPage = listOf(old)
        val offsets = mutableListOf<Int>()
        fun refresh() = readJobPages(2) { offset ->
            offsets += offset
            if (offset == 0) CraftApi.JobsPage(listOf(recent), 1) else CraftApi.JobsPage(olderPage, null)
        }.jobs
        assertEquals("processing", refresh().last().status)
        olderPage = listOf(old.copy(status = "completed", driveArchive = CraftDriveArchive(CraftArchiveStatus.Archived, "owned")))
        val changed = refresh().last()
        assertEquals("completed", changed.status)
        assertEquals(CraftArchiveStatus.Archived, changed.driveArchive?.status)
        olderPage = emptyList()
        assertEquals(listOf(recent), refresh())
        assertEquals(listOf(0, 1, 0, 1, 0, 1), offsets)
    }

    @Test fun cancellingAShareStopsAStalledMediaRequest() {
        val destination = Files.createTempDirectory("highlightcraft-stalled").toFile()
        val worker = Executors.newSingleThreadExecutor()
        val cancellation = ApiCancellation()
        try {
            ServerSocket(0, 1, InetAddress.getByName("127.0.0.1")).use { server ->
                server.soTimeout = 5_000
                val client = CraftApi("http://127.0.0.1:${server.localPort}", allowLoopbackHttp = true)
                val session = CraftSession(client.base, uploadId, "test", "Test", "fixture", "fixture", Long.MAX_VALUE)
                val future = worker.submit {
                    client.downloadPreview(session, uploadId, "best_points_reel.mp4", destination.resolve("share.mp4"), cancellation)
                }
                server.accept().use { connection ->
                    connection.soTimeout = 5_000
                    assertTrue(connection.getInputStream().bufferedReader().readLine().startsWith("GET /api/jobs/"))
                    cancellation.cancel()
                    assertTrue(assertThrows(ExecutionException::class.java) { future.get(3, TimeUnit.SECONDS) }.cause is IOException)
                    assertTrue(destination.listFiles().orEmpty().isEmpty())
                }
            }
        } finally {
            cancellation.cancel()
            worker.shutdownNow()
            destination.deleteRecursively()
        }
    }

    @Test fun acceptsTheSameWorkspaceAndNormalizesItsDefaultPort() {
        assertEquals("https://craft.example/pingpong-highlight", workspace.base)
        assertEquals(uploadId, workspace.uploadId("/pingpong-highlight/api/uploads/$uploadId"))
        assertEquals(uploadId, workspace.uploadId("https://CRAFT.example:443/pingpong-highlight/api/uploads/$uploadId"))
    }

    @Test fun rejectsUploadLocationsOutsideTheAuthenticatedWorkspace() {
        val badLocations = listOf(
            "https://other.example/pingpong-highlight/api/uploads/$uploadId",
            "//other.example/pingpong-highlight/api/uploads/$uploadId",
            "http://craft.example/pingpong-highlight/api/uploads/$uploadId",
            "https://craft.example:8443/pingpong-highlight/api/uploads/$uploadId",
            "https://owner@craft.example/pingpong-highlight/api/uploads/$uploadId",
            "/another-pingpong/api/uploads/$uploadId",
            "/pingpong-highlight/api/uploads/$uploadId?foreign=true",
            "/pingpong-highlight/api/uploads/$uploadId#fragment",
            "/pingpong-highlight/api/uploads/../uploads/$uploadId",
        )
        badLocations.forEach { location ->
            assertThrows(location, IOException::class.java) { workspace.uploadId(location) }
        }
    }

    @Test fun cleartextIsOnlyAllowedForExplicitLoopbackTesting() {
        assertThrows(IllegalArgumentException::class.java) { ApiWorkspace("http://localhost:8999/workspace") }
        assertThrows(IllegalArgumentException::class.java) { ApiWorkspace("http://local.example", allowLoopbackHttp = true) }
        assertEquals("http://127.0.0.1:8999/workspace", ApiWorkspace("http://127.0.0.1:8999/workspace", true).base)
    }
}
