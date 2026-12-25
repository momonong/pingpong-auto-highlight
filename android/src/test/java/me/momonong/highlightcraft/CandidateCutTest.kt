package me.momonong.highlightcraft

import com.google.gson.JsonParser
import org.junit.Assert.*
import org.junit.Test

class CandidateCutTest {
    private val payload = JsonParser.parseString("""
        {
          "schema":"highlightcraft.cuts.v1", "job_id":"demo", "generation":"${"f".repeat(32)}",
          "revision":3, "duration_ms":2966500, "min_ms":300, "max_ms":90000,
          "clips":[
            {"id":"c47","number":47,"start_ms":1288864,"end_ms":1302236,
             "initial_start_ms":1295864,"initial_end_ms":1302236,"decision":"pending",
             "model":{"rally_start":1298.864,"rally_end":1299.536,"selection":"below-score-threshold",
                      "score":0.57,"scene":{"type":"match_play"}},"garmin":false},
            {"id":"m98","number":98,"start_ms":2416000,"end_ms":2424000,
             "initial_start_ms":2416000,"initial_end_ms":2424000,"decision":"keep","model":null,"garmin":false}
          ]
        }
    """).asJsonObject

    @Test fun trimsPreserveTheModelWindowAndUseAbsoluteSourceTimes() {
        val sheet = parseCuts(payload, "demo")
        val clip = sheet.clips.first()
        assertEquals("低於模型門檻", clip.reason)
        assertEquals(1298864, clip.coreStart)
        assertEquals(1299536, clip.coreEnd)
        assertEquals(1295864, clip.originalStart)
        assertEquals(1288864, clip.start)
        assertEquals("21:28.8", cutClock(clip.start))
        assertEquals("手動補球", sheet.clips.last().reason)
        assertEquals(clip.start - 6000, clip.preview(sheet).start)
        assertEquals(clip.end + 6000, clip.preview(sheet).end)
        assertEquals(clip.end - sheet.minMs, clip.trim(sheet,true,clip.end).start)
        assertEquals(clip.start + sheet.maxMs, clip.trim(sheet,false,sheet.duration).end)
        val json = CutEdit(sheet,clip.id,clip.start,clip.end,"reject").json()
        assertEquals("reject",json["decision"].asString)
        assertEquals(3,json["revision"].asInt)
        assertFalse(json.has("model"))
        assertFalse(CutEdit(sheet,null,0,300,"pending").json().has("id"))
        assertThrows(IllegalArgumentException::class.java) { parseCuts(payload,"other") }
    }

    @Test fun supplementTimeAcceptsLocalizedInputAndRejectsInvalidClocks() {
        assertEquals(2421000, parseCutTime("40:21",2966500))
        assertEquals(2421050, parseCutTime("40：21.05",2966500))
        assertEquals(0, parseCutTime("0:00",2966500))
        for (s in listOf("40:60", "49:26.5", "40:21.0000", "-2:30", "99999:00")) {
            assertNull(parseCutTime(s,2966500))
        }
    }

    @Test fun aFinishedAnalysisIsEditableWithoutAReel() {
        val job = CraftJob("abc", "match.mp4", "completed", 1.0, null, null, candidateCount = 0)
        assertEquals("待挑球",jobFilm(job).status)
        assertFalse(jobFilm(job).playable)
        assertEquals(0,jobFilm(job).candidateCount)
        assertEquals("剪輯完成",jobFilm(job.copy(candidateCount=null)).status)
    }
}
