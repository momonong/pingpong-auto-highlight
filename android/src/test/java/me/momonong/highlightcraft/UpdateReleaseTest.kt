package me.momonong.highlightcraft

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class UpdateReleaseTest {
    private val packageName = "me.momonong.highlightcraft"
    private val sha256 = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    private val validJson = """
        {"packageName":"$packageName","versionCode":8,"versionName":"1.2.0",
         "sizeBytes":3,"sha256":"${sha256.uppercase()}"}
    """.trimIndent()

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
