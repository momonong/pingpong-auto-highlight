package me.momonong.highlightcraft

import java.nio.file.Files
import kotlinx.coroutines.runBlocking
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class UpdateReleaseTest {
    private val packageName = "me.momonong.highlightcraft"
    private val sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    private val validJson = """
        {"packageName":"$packageName","versionCode":8,"versionName":"1.2.0",
         "sizeBytes":3,"sha256":"${sha256.uppercase()}"}
    """.trimIndent()

    @Test fun prefersTheVersionedFeedWithoutSendingAWorkspaceCookie() = runBlocking {
        val requested = mutableListOf<String>()
        val client = UpdateClient(packageName, OkHttpClient.Builder().addInterceptor { chain ->
            val request = chain.request()
            requested += request.url.encodedPath
            assertEquals(null, request.header("Cookie"))
            Response.Builder().request(request).protocol(Protocol.HTTP_1_1)
                .code(200).message("OK").body(validJson.toResponseBody()).build()
        }.build())
        assertEquals(8, client.check()?.versionCode)
        assertEquals(listOf("/pingpong/static/mobile/latest-v2.json"), requested)
    }

    @Test fun fallsBackToLegacyFeedOnlyWhenTheVersionedFeedIsMissing() {
        val paths = mutableListOf<String>()
        var versionedResponse = 404
        val client = UpdateClient(packageName, OkHttpClient.Builder().addInterceptor { chain ->
            val request = chain.request()
            val endpoint = request.url.pathSegments.last()
            paths += endpoint
            val status = if (endpoint == "latest-v2.json") versionedResponse else 200
            Response.Builder().request(request).protocol(Protocol.HTTP_1_1)
                .code(status).message("fixture response").body(validJson.toResponseBody()).build()
        }.build())

        assertEquals(8, runBlocking { client.check()?.versionCode })
        assertEquals(listOf("latest-v2.json", "latest.json"), paths)
        paths.clear()
        versionedResponse = 503
        assertThrows(UpdateFailure::class.java) { runBlocking { client.check() } }
        assertEquals(listOf("latest-v2.json"), paths)
    }

    @Test fun updateDownloadUsesOnlyTheOfficialWorkspaceSession() {
        val temp = Files.createTempDirectory("apk-session-").toFile()
        try {
            val requested = mutableListOf<String?>()
            val http = OkHttpClient.Builder().addInterceptor { chain ->
                val request = chain.request()
                assertEquals("https://momonong.me/pingpong/static/mobile/highlightcraft-8.apk", request.url.toString())
                val cookie = request.header("Cookie")
                requested += cookie
                val valid = cookie == "studio_session=test-cookie-good"
                Response.Builder().request(request).protocol(Protocol.HTTP_1_1)
                    .code(if (valid) 200 else 401).message(if (valid) "OK" else "Unauthorized")
                    .body((if (valid) "abc" else "").toResponseBody()).build()
            }.build()
            val client = UpdateClient(packageName, http)
            val store = UpdatePackageStore(temp) { _, _ -> }
            val release = parseUpdateRelease(validJson.encodeToByteArray(), packageName)
            fun session(base: String, token: String, expiresAt: Long = Long.MAX_VALUE) = CraftSession(
                base, "0123456789abcdef0123456789abcdef", "tester", "Tester", "studio_session", token, expiresAt,
            )
            assertThrows(UpdateFailure::class.java) { runBlocking { client.download(release, store, null) } }
            assertThrows(UpdateFailure::class.java) {
                runBlocking { client.download(release, store, session("https://example.org/pingpong", "test-cookie-good")) }
            }
            assertThrows(UpdateFailure::class.java) {
                runBlocking { client.download(release, store, session(OFFICIAL_UPDATE_BASE, "test-cookie-good", 1L)) }
            }
            assertThrows(UpdateSignInRequired::class.java) {
                runBlocking { client.download(release, store, session(OFFICIAL_UPDATE_BASE, "test-cookie-stale")) }
            }
            val progress = mutableListOf<Long>()
            val verified = runBlocking {
                client.download(release, store, session(OFFICIAL_UPDATE_BASE, "test-cookie-good"), progress::add)
            }
            assertEquals("abc", verified.file.readText())
            assertEquals(listOf(3L), progress)
            assertEquals(listOf("studio_session=test-cookie-stale", "studio_session=test-cookie-good"), requested)
        } finally {
            temp.deleteRecursively()
        }
    }

    @Test fun reauthenticationAcceptsOnlyAUsableOfficialLoginWithADifferentCookie() {
        fun session(base: String, token: String, expiresAt: Long = Long.MAX_VALUE) = CraftSession(
            base, "0123456789abcdef0123456789abcdef", "tester", "Tester", "studio_session", token, expiresAt,
        )
        val rejected = session(OFFICIAL_UPDATE_BASE, "test-cookie-stale")
        val renamed = CraftSession(OFFICIAL_UPDATE_BASE, rejected.userId, rejected.username, rejected.displayName,
            "renamed_session", "test-cookie-stale", Long.MAX_VALUE)

        assertFalse(session(OFFICIAL_UPDATE_BASE, "test-cookie-stale").isFreshUpdateLogin(rejected))
        assertFalse(renamed.isFreshUpdateLogin(rejected))
        assertFalse(session(OFFICIAL_UPDATE_BASE, "test-cookie-expired", 1L).isFreshUpdateLogin(rejected))
        assertFalse(session("https://example.org/pingpong", "test-cookie-fresh").isFreshUpdateLogin(rejected))
        assertTrue(session(OFFICIAL_UPDATE_BASE, "test-cookie-fresh").isFreshUpdateLogin(rejected))
    }

    @Test fun officialFeedAndApkUseTheFixedHighlightCraftOrigin() {
        val endpoints = UpdateEndpoints(OFFICIAL_UPDATE_BASE)
        assertEquals("https://momonong.me/pingpong/static/mobile/latest.json", endpoints.latest)
        assertEquals("https://momonong.me/pingpong/static/mobile/highlightcraft-7.apk", endpoints.apk(7))
    }

    @Test fun endpointsStayUnderTheConfiguredHttpsBase() {
        val endpoints = UpdateEndpoints("https://example.org:8443/highlightcraft/")
        assertEquals("https://example.org:8443/highlightcraft/static/mobile/latest.json", endpoints.latest)
        assertEquals("https://example.org:8443/highlightcraft/static/mobile/highlightcraft-8.apk", endpoints.apk(8))
    }

    @Test fun rejectsNonHttpsAndAmbiguousServerBases() {
        listOf(
            "http://example.org",
            "https://user@example.org",
            "https://example.org/projects/../highlightcraft",
            "https://example.org/highlight%2fcraft",
            "https://example.org/app?url=evil",
            "https://example.org/app#fragment",
            "https:///app",
        ).forEach { base ->
            assertThrows(base, UpdateFailure::class.java) { UpdateEndpoints(base) }
        }
    }

    @Test fun readsTheReleaseIdentityAndNormalizesItsDigest() {
        assertEquals(
            UpdateRelease(packageName, 8, "1.2.0", 3L, sha256),
            parseUpdateRelease(validJson.encodeToByteArray(), packageName),
        )
    }

    @Test fun readsOptionalReleaseNotesInPublicationOrder() {
        val json = validJson.dropLast(1) + ",\"releaseNotes\":[\" 折疊螢幕新版面 \" ,\"下載進度\"]}"
        assertEquals(listOf("折疊螢幕新版面", "下載進度"), parseUpdateRelease(json.encodeToByteArray(), packageName).releaseNotes)
        assertTrue(parseUpdateRelease(validJson.encodeToByteArray(), packageName).releaseNotes.isEmpty())
    }

    @Test fun rejectsMalformedReleaseNotes() {
        val notesValues = listOf("null", "[]", "[42]", "[\"   \"]", "[\"\\u202e\"]",
            List(9) { "\"一項更新\"" }.joinToString(prefix = "[", postfix = "]"),
            "[\"更新\"],\"releaseNotes\":[\"另一項\"]")
        for (value in notesValues) {
            val json = validJson.dropLast(1) + ",\"releaseNotes\":$value}"
            assertThrows(value, UpdateFailure::class.java) { parseUpdateRelease(json.encodeToByteArray(), packageName) }
        }
    }

    @Test fun rejectsMalformedOrConflictingMetadata() {
        listOf(
            validJson.replace("1.2.0", ""),
            validJson.replace("1.2.0", "\\u202e1.2.0"),
            validJson.replace("me.momonong.highlightcraft", "com.example.other"),
            validJson.replace(":8", ":0"),
            validJson.replace(":8", ":8.0"),
            validJson.replace(":8", ":\"8\""),
            validJson.replace(":3", ":134217729"),
            validJson.replace(sha256.uppercase(), "xyz"),
            validJson.replace("\"versionCode\":8", "\"versionCode\":2,\"versionCode\":8"),
            validJson + "{}",
        ).forEach { json ->
            assertThrows(json, UpdateFailure::class.java) { parseUpdateRelease(json.encodeToByteArray(), packageName) }
        }
    }

    @Test fun rejectsAnApkWithDifferentBytesOrLength() {
        val release = parseUpdateRelease(validJson.encodeToByteArray(), packageName)
        verifyUpdateBytes("abc".byteInputStream(), release)
        listOf("ab", "abd", "abcd").forEach { data ->
            assertThrows(data, UpdateFailure::class.java) { verifyUpdateBytes(data.byteInputStream(), release) }
        }
    }

    @Test fun requiresExactCurrentSignerSetAndMatchingNewerPackageIdentity() {
        val release = parseUpdateRelease(validJson.encodeToByteArray(), packageName)
        val installed = UpdatePackageIdentity(packageName, 7L, "1.1.0", setOf("the-current-signer"))
        val candidate = installed.copy(versionCode = 8L, versionName = "1.2.0")
        verifyUpdatePackage(installed, candidate, release)
        listOf(
            candidate.copy(packageName = "me.momonong.notes"),
            candidate.copy(versionCode = 7L),
            candidate.copy(versionCode = 9L),
            candidate.copy(versionName = "1.2.1"),
            candidate.copy(signers = emptySet()),
            candidate.copy(signers = setOf("different-signer")),
            candidate.copy(signers = setOf("the-current-signer", "added-signer")),
        ).forEach { apk ->
            assertThrows(UpdateFailure::class.java) { verifyUpdatePackage(installed, apk, release) }
        }
        assertThrows(UpdateFailure::class.java) { verifyUpdatePackage(candidate, candidate, release) }
    }
}
