package me.momonong.highlightcraft

import java.io.File
import java.io.IOException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class PlaybackCacheTest {
    @get:Rule val temporary = TemporaryFolder()

    private val reel = PlaybackKey("https://example.test/studio\nowning-user", "job-id", "reel.mp4", "revision-1")
    private val point = reel.copy(filename = "point_001_rank_01.mp4")

    @Test fun switchingClipsAndReopeningTheAppReuseBothCompletedFiles() = withCache { cache, scope, dir ->
        var downloads = 0
        suspend fun play(store: PlaybackCache, key: PlaybackKey) = store.open(key) { stage, _ ->
            downloads++
            stage.writeText(key.filename)
        }
        assertNull(cache.cachedFile(reel))
        val first = play(cache, reel)
        assertFalse(first.fromCache)
        assertEquals(first.file, cache.cachedFile(reel))
        assertNull(cache.cachedFile(reel.copy(owner = "another-user")))
        assertNull(cache.cachedFile(reel.copy(revision = "revision-2")))
        val second = play(cache, point)
        assertFalse(second.fromCache)
        val reopened = PlaybackCache(dir, scope)
        val cached = play(reopened, reel)
        assertTrue(cached.fromCache)
        assertEquals(first.file, cached.file)
        assertTrue(play(reopened, point).fromCache)
        assertEquals(2, downloads)
    }

    @Test fun reopeningWhileDownloadIsInFlightWaitsForTheSameRequest() = withCache { cache, scope, _ ->
        val started = CompletableDeferred<Unit>()
        val finish = CompletableDeferred<Unit>()
        val first = scope.async {
            cache.open(point) { stage, _ -> started.complete(Unit); finish.await(); stage.writeText("ready") }
        }
        started.await()
        first.cancelAndJoin()
        val reopened = scope.async { cache.open(point) { _, _ -> fail("Started a duplicate download") } }
        finish.complete(Unit)
        assertEquals("ready", reopened.await().file.readText())
        assertTrue(cache.open(point) { _, _ -> fail("Reloaded a completed file") }.fromCache)
    }

    @Test fun ownerRevisionAndLogoutCannotReuseAnUnrelatedFile() = withCache { cache, _, _ ->
        suspend fun play(key: PlaybackKey) = cache.open(key) { stage, _ -> stage.writeText(key.owner + key.revision) }
        val old = play(point)
        assertFalse(play(point.copy(owner = "another-workspace-account")).fromCache)
        assertFalse(play(point.copy(revision = "reprocessed")).fromCache)
        cache.clear()
        assertFalse(old.file.exists())
        assertFalse(play(point).fromCache)
    }

    @Test fun partialDownloadIsNeverCachedAndTheOldestFileIsEvicted() = withCache { _, scope, dir ->
        var now = System.currentTimeMillis()
        val cache = PlaybackCache(dir, scope, maxBytes = 10, now = { now })
        val old = cache.open(reel) { stage, _ -> stage.writeText("123456") }
        now += 1_000
        try {
            cache.open(point) { stage, _ -> stage.writeText("partial"); throw IOException("link lost") }
            fail("Incomplete download was accepted")
        } catch (error: IOException) {
            assertEquals("link lost", error.message)
        }
        assertEquals(listOf(old.file), dir.listFiles()?.toList())
        val replaced = cache.open(point) { stage, _ -> stage.writeText("123456") }
        assertFalse(replaced.fromCache)
        assertFalse(old.file.exists())
        assertEquals(6L, replaced.file.length())
    }

    private fun withCache(action: suspend (PlaybackCache, CoroutineScope, File) -> Unit) = runBlocking {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val dir = temporary.newFolder("playback")
        try { withTimeout(5_000) { action(PlaybackCache(dir, scope), scope, dir) } }
        finally { scope.cancel() }
    }
}
