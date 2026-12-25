package me.momonong.highlightcraft

import com.google.gson.JsonParser
import org.junit.Assert.*
import org.junit.Test

class MatchDataTest {
    @Test fun libraryUsesRecordingTimestampWithoutChangingNamesForSharingOrUpload() {
        val job = CraftJob("j", "PXL_20261225_082347123.mp4", "completed", 1.0, null, null,
            recordingDate = "2026-12-25", recordingTime = "08:23:47", displayTitle = "週五雙打")
        val row = jobFilm(job)
        assertEquals("2026/12/25 08:23:47", row.libraryTitle)
        assertEquals("週五雙打", row.title)
        assertEquals("週五雙打", row.caption)
        assertEquals("2026/12/25 · 週五雙打", jobFilm(job.copy(recordingTime = null)).libraryTitle)
        assertEquals("週五雙打", jobFilm(job.copy(recordingDate = null, recordingTime = null)).libraryTitle)
        val draft = row.copy(source = Source.Draft, title = job.filename)
        assertEquals(row.libraryTitle, draft.libraryTitle)
        assertEquals("PXL_20261225_082347123.mp4", draft.title)
        assertEquals("決賽.mp4", draft.copy(title = "決賽.mp4").libraryTitle)
    }

    @Test fun recordingDisplayPrefersValidatedCaptureMetadataAndHidesOpaqueNames() {
        val item = JsonParser.parseString(
            """{"filename":"dd7fb7c3cc4a94ee39791b174552234f.mp4","created_at":"2026-12-04T11:22:33Z",
                "result":{"recording_date":"2026-02-29","recorded_at":"2026-12-02T23:55:00-05:00",
                "display_title":"下半場.mp4"}}"""
        ).asJsonObject
        assertEquals(SourceDisplay("2026-12-02", "23:55:00", "下半場"), parseSourceDisplay(item))
        item.remove("result")
        assertEquals(SourceDisplay(null, null, null), parseSourceDisplay(item))
    }

    @Test fun pixelLegacyDateAndTimeRequireARealCalendarDayAndClock() {
        val item = JsonParser.parseString(
            """{"filename":"PXL_20240229_230015987.MP.mp4","created_at":"2026-12-04"}"""
        ).asJsonObject
        assertEquals(SourceDisplay("2024-02-29", "23:00:15", null), parseSourceDisplay(item))
        item.addProperty("filename", "PXL_20230229_250015987.mp4")
        assertEquals(SourceDisplay(null, null, null), parseSourceDisplay(item))
    }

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
