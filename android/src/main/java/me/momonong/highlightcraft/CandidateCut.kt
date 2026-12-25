package me.momonong.highlightcraft

import com.google.gson.JsonObject
import java.util.Locale
import kotlin.math.roundToInt

internal data class CandidateCut(
    val id: String, val number: Int, val start: Int, val end: Int, val originalStart: Int, val originalEnd: Int,
    val decision: String, val selection: String, val watch: Boolean, val score: Double?, val scene: String?,
    val coreStart: Int? = null, val coreEnd: Int? = null,
) {
    val recommended get() = watch || selection == "selected"
    val reason get() = when {
        watch -> "Garmin 標記"
        selection == "manual" -> "手動補球"
        selection == "selected" -> "模型推薦"
        selection == "below-score-threshold" -> "低於模型門檻"
        selection == "duration-budget" -> "超出自動片長"
        selection == "point-cap" -> "超出自動球數"
        scene == "warm_up_drill" -> "模型判為暖身"
        scene == "idle" -> "模型判為空檔"
        selection == "scene-filtered" -> "場景未通過"
        else -> "一般候選"
    }
    val status get() = when (decision) { "keep" -> "保留"; "reject" -> "不選"; else -> "待決定" }
    fun preview(sheet: CutSheet) = PreviewRange(sheet.generation,
        (start - 6_000).coerceAtLeast(0), minOf(end.toLong() + 6_000, sheet.duration.toLong()).toInt())
    fun trim(sheet: CutSheet, left: Boolean, value: Int): CandidateCut = if (left) {
        copy(start = value.coerceIn(maxOf(0, end - sheet.maxMs), end - sheet.minMs))
    } else {
        copy(end = value.coerceIn(start + sheet.minMs, minOf(sheet.duration.toLong(), start.toLong() + sheet.maxMs).toInt()))
    }
}

internal data class PreviewRange(val generation: String, val start: Int, val end: Int)
internal data class CutSheet(
    val generation: String, val revision: Int, val duration: Int, val minMs: Int, val maxMs: Int,
    val clips: List<CandidateCut>,
) {
    fun version() = JsonObject().apply {
        addProperty("generation", generation)
        addProperty("revision", revision)
    }
}

internal data class CutEdit(val sheet: CutSheet, val id: String?, val start: Int, val end: Int, val decision: String) {
    fun json() = sheet.version().apply {
        if (id != null) addProperty("id", id)
        addProperty("start_ms", start)
        addProperty("end_ms", end)
        addProperty("decision", decision)
    }
}

internal data class CutActions(
    val loadOrSave: suspend (Film, CutEdit?) -> CutSheet,
    val render: suspend (Film, CutSheet) -> Unit,
    val preview: suspend (Film, PreviewRange, (Long, Long?) -> Unit) -> PlaybackMedia,
)

internal fun parseCuts(data: JsonObject, job: String): CutSheet {
    require(data["job_id"].asString == job && data["schema"].asString == "highlightcraft.cuts.v1")
    val generation = data["generation"].asString
    val duration = data["duration_ms"].asInt
    val min = data["min_ms"].asInt
    val max = data["max_ms"].asInt
    require(API_ENTITY_ID.matches(generation) && min in 1..duration && max >= min)
    val ids = mutableSetOf<String>()
    val clips = data.getAsJsonArray("clips").map {
        val row = it.asJsonObject
        val model = row["model"]?.takeIf { m -> m.isJsonObject }?.asJsonObject
        val scene = model?.get("scene")?.takeIf { s -> s.isJsonObject }?.asJsonObject
        val clip = CandidateCut(row["id"].asString, row["number"].asInt, row["start_ms"].asInt,
            row["end_ms"].asInt, row["initial_start_ms"].asInt, row["initial_end_ms"].asInt,
            row["decision"].asString, model?.get("selection")?.asString ?: if (model == null) "manual" else "candidate",
            row["garmin"].asBoolean, model?.get("score")?.takeIf { n -> n.isJsonPrimitive }?.asDouble,
            scene?.get("type")?.takeIf { t -> t.isJsonPrimitive }?.asString,
            model?.get("rally_start")?.let { t -> (t.asDouble * 1000).roundToInt() },
            model?.get("rally_end")?.let { t -> (t.asDouble * 1000).roundToInt() })
        require(ids.add(clip.id) && clip.start >= 0 && clip.end <= duration && clip.end - clip.start in min..max)
        require(clip.originalStart >= 0 && clip.originalEnd <= duration && clip.originalEnd - clip.originalStart in min..max)
        require(clip.decision in listOf("keep", "reject", "pending"))
        clip
    }
    return CutSheet(generation, data["revision"].asInt, duration, min, max, clips)
}

internal fun cutClock(ms: Int) = String.format(Locale.ROOT, "%d:%02d.%d",
    ms / 60000, ms / 1000 % 60, ms / 100 % 10)

internal fun cutSeconds(ms: Int) = String.format(Locale.ROOT, "%.1f 秒", ms / 1000.0)

internal fun parseCutTime(value: String, duration: Int): Int? {
    val match = Regex("""(\d{1,5})[:：]([0-5]\d)(?:\.(\d{1,3}))?""").matchEntire(value.trim()) ?: return null
    val ms = match.groupValues[1].toLong() * 60000 + match.groupValues[2].toLong() * 1000 +
        match.groupValues[3].padEnd(3,'0').toLong()
    return ms.takeIf { it in 0L until duration.toLong() }?.toInt()
}
