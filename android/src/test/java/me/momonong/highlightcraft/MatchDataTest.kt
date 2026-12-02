package me.momonong.highlightcraft

import com.google.gson.JsonParser
import org.junit.Assert.*
import org.junit.Test

class MatchDataTest {
    @Test fun privateArchiveRetainsOnlyItsOwnGoogleDriveDestination() {
        val archive = JsonParser.parseString(
            """{"status":"archived","drive_file_id":"aBcDeFgHiJkLmN","filename":"決賽.mp4",
                "web_view_link":"https://drive.google.com/file/d/aBcDeFgHiJkLmN/view"}"""
        ).asJsonObject
        val expected = "https://drive.google.com/file/d/aBcDeFgHiJkLmN/view"
        assertEquals("決賽.mp4", parseCraftDriveArchive(archive)?.filename)
        assertEquals(expected, parseCraftDriveArchive(archive)?.viewUrl)
        archive.addProperty("web_view_link", "https://drive.google.com/file/d/notTheReportedFile/view")
        assertEquals(expected, parseCraftDriveArchive(archive)?.viewUrl)
        archive.addProperty("status", "failed")
        assertNull(parseCraftDriveArchive(archive)?.viewUrl)
        assertNull(parseCraftDriveArchive(archive)?.filename)
    }

    @Test fun matchDetailsReadMetricsFromTheServerAndLeaveAbsentMetricsUnknown() {
        val result = JsonParser.parseString(
            """{"algorithm_version":"point-reel-v5.5-scene-cascade",
                "media":{"duration":180.5},"summary":{"reel_duration":43.75,"point_count":0},
                "editing":{"width":1920,"height":1080,"fps":29.97}}"""
        ).asJsonObject
        val evidence = parseMatchTechnicalData(result)
        assertEquals("point-reel-v5.5-scene-cascade", evidence?.algorithm)
        assertEquals(180.5, evidence?.sourceSeconds)
        assertEquals(43.75, evidence?.reelSeconds)
        assertEquals(0, evidence?.pointCount)
        assertEquals(1920, evidence?.width)
        assertEquals(1080, evidence?.height)
        assertEquals(29.97, evidence?.framesPerSecond)
        result.remove("summary")
        assertNull(parseMatchTechnicalData(result)?.pointCount)
    }
}
