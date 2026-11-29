package me.momonong.highlightcraft

import java.io.IOException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class ApiTransferBoundaryTest {
    private val workspace = ApiWorkspace("https://Craft.example:443/pingpong-highlight/")
    private val uploadId = "f0e9729e64b7491299dcaa8db66b44ea"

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
