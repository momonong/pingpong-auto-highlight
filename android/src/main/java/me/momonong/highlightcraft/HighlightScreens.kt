package me.momonong.highlightcraft

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.luminance
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import java.text.DecimalFormat
import java.util.Locale
import kotlin.math.roundToLong
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

@Composable internal fun HighlightLibrary(
    state: StudioState, list: LazyListState, selected: String?, choose: (String) -> Unit,
    settings: () -> Unit, library: () -> Unit, refresh: () -> Unit, earlier: () -> Unit,
) {
    val matches = state.films.filter { it.source == Source.Job && (it.highlights.isNotEmpty() || it.candidateCount != null) }
    val groups = matches.groupBy { it.recordingDate }.entries.sortedByDescending { it.key.orEmpty() }
    LazyColumn(state = list, modifier = Modifier.fillMaxSize().semantics { contentDescription = "精華比賽清單" },
        contentPadding = PaddingValues(20.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        item {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(if (matches.any { it.candidateCount != null && it.highlights.isEmpty() }) "挑球與精華" else "已剪好的比賽", Modifier.weight(1f).semantics { heading() },
                    style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.SemiBold)
                if (state.workspaceSession != null) IconButton(onClick = refresh, enabled = !state.refreshing,
                    modifier = Modifier.semantics { contentDescription = "重新整理精華" }) { Glyph(Mark.Refresh) }
            }
        }
        if (state.syncError != null && state.workspaceSession != null) item {
            Text(state.syncError, color = MaterialTheme.colorScheme.error)
            TextButton(onClick = refresh, enabled = !state.refreshing) { Text("重新載入") }
        }
        if (matches.isEmpty()) item {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                when {
                    !state.initialized || (state.workspaceSession != null && state.refreshing) -> Subtext("正在讀取比賽精華…")
                    state.workspaceSession == null -> {
                        Subtext("登入後就能查看比賽精華、挑球並分享。")
                        OutlinedButton(onClick = settings) { Text(if (state.phoneLinked) "指紋登入" else "連結這支手機") }
                    }
                    state.syncError == null -> {
                        SectionTitle(if (state.hasEarlierJobs) "這批比賽還沒有可播放的精華" else "還沒有可播放的精華")
                        Subtext(if (state.hasEarlierJobs) "可繼續查看更早的比賽，或回到影片庫查看剪輯進度。"
                            else "比賽剪好後會出現在這裡。你可以先到影片庫加入原片或查看剪輯進度。")
                        OutlinedButton(onClick = library) { Text("回到影片庫") }
                    }
                }
            }
        }
        groups.forEach { (day, recordings) ->
            item(key = "recording-day/${day.orEmpty()}") {
                Text(recordingDateLabel(day), Modifier.semantics { heading() },
                    style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            items(recordings, key = { it.key }) { film ->
                val points = film.highlights.count { it.kind == HighlightKind.Point }
                val hasReel = film.highlights.any { it.kind == HighlightKind.Reel }
                val summary = listOfNotNull(
                    film.candidateCount?.let { if (!hasReel) "待挑球 · $it 段候選" else null },
                    if (hasReel) "整場精華" else null,
                    if (points > 0) "$points 段單球" else null).joinToString(" · ")
                Surface(onClick = { choose(film.key) }, shape = MaterialTheme.shapes.small,
                    color = if (selected == film.key) MaterialTheme.colorScheme.secondaryContainer
                        else MaterialTheme.colorScheme.surfaceContainerLowest) {
                    Row(Modifier.fillMaxWidth().padding(14.dp), verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            Text(film.title, fontWeight = FontWeight.Medium)
                            Subtext(summary)
                        }
                        Glyph(Mark.Chevron, size = 16.dp)
                    }
                }
            }
        }
        if (state.hasEarlierJobs) item {
            state.historyError?.let { Text(it, color = MaterialTheme.colorScheme.error) }
            OutlinedButton(onClick = earlier, enabled = !state.refreshing, modifier = Modifier.fillMaxWidth()) {
                Text(if (state.loadingEarlierJobs) "正在讀取比賽…" else "載入更早的比賽")
            }
        }
    }
}

internal enum class HighlightDestination { Share, Save }

internal data class HighlightExportAction(
    val progress: String?, val error: String?, val start: (List<String>, HighlightDestination) -> Unit, val cancel: () -> Unit,
)

@Composable internal fun rememberHighlightExport(
    film: Film?, export: suspend (Film, List<String>, HighlightDestination, (String) -> Unit) -> Unit,
): HighlightExportAction {
    val scope = rememberCoroutineScope()
    var task by remember { mutableStateOf<Job?>(null) }
    var progress by remember { mutableStateOf<String?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    return HighlightExportAction(progress, error, start = { names, destination ->
        if (film != null && names.isNotEmpty() && task?.isActive != true) {
            progress = "正在準備影片…"
            error = null
            task = scope.launch {
                try { export(film, names, destination) { progress = it } }
                catch (cancelled: CancellationException) { throw cancelled }
                catch (failure: Exception) { error = failure.message ?: "無法準備影片，請再試一次。" }
                finally { progress = null }
            }
        }
    }, cancel = { task?.cancel() })
}

@Composable internal fun HighlightMatch(
    film: Film, play: (HighlightVideo) -> Unit, chosen: List<String>,
    choose: (List<String>) -> Unit, export: HighlightExportAction, spacing: Dp, reelPlaybackAction: Boolean,
    playing: HighlightVideo?, pointCardsFirst: Boolean,
) {
    val reel = film.highlights.firstOrNull { it.kind == HighlightKind.Reel }
    val points = film.highlights.filter { it.kind == HighlightKind.Point }
    val selected = points.filter { it.filename in chosen }.map { it.filename }
    val busy = export.progress != null
    val listState = rememberLazyListState()
    LaunchedEffect(pointCardsFirst, playing?.filename) {
        if (pointCardsFirst) {
            val index = points.indexOfFirst { it.filename == playing?.filename }
            if (index >= 0) listState.scrollToItem(index)
        }
    }
    val reelActions: @Composable () -> Unit = {
        if (reel != null) {
            if (reelPlaybackAction) Button(onClick = { play(reel) },
                modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp)) {
                Glyph(Mark.Play, size = 16.dp); Spacer(Modifier.width(8.dp)); Text("播放整場精華")
            }
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                TextButton(onClick = { export.start(listOf(reel.filename), HighlightDestination.Share) }, enabled = !busy) {
                    Text("分享整場精華")
                }
                TextButton(onClick = { export.start(listOf(reel.filename), HighlightDestination.Save) }, enabled = !busy) {
                    Text("儲存整場精華")
                }
            }
        }
    }
    Column(Modifier.fillMaxSize()) {
        LazyColumn(Modifier.weight(1f).fillMaxWidth(), state = listState,
            contentPadding = PaddingValues(horizontal = spacing, vertical = if (pointCardsFirst) 8.dp else 12.dp),
            verticalArrangement = Arrangement.spacedBy(spacing / 2)) {
            if (!pointCardsFirst) {
                if (reel != null) item(key = "reel-actions") { reelActions() }
                item(key = "point-heading") {
                    HorizontalDivider()
                    Spacer(Modifier.height(12.dp))
                    SectionTitle("逐球挑選")
                    if (points.isEmpty()) Subtext("這場比賽只有整場精華。")
                }
            }
            items(points, key = { it.filename }) { point ->
                PointCard(point, checked = point.filename in selected, selecting = !busy,
                    playing = point.filename == playing?.filename, play = { play(point) }) { checked ->
                    choose(if (checked) selected + point.filename else selected - point.filename)
                }
            }
            if (pointCardsFirst && reel != null) item(key = "reel-actions") { reelActions() }
        }
        if (points.isNotEmpty() || busy || export.error != null) {
            HorizontalDivider()
            Column(Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp)) {
                export.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                if (export.progress != null) Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(export.progress, Modifier.weight(1f), style = MaterialTheme.typography.bodySmall)
                    TextButton(onClick = export.cancel) { Text("取消準備") }
                } else if (points.isNotEmpty()) {
                    val count = selected.size
                    Subtext(when (count) {
                        0 -> "勾選想放進精華的好球"
                        1 -> "已選 1 球"
                        else -> "已選 $count 球 · 依比賽順序合成 1 支影片"
                    })
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(onClick = { export.start(selected, HighlightDestination.Share) }, enabled = count > 0,
                            modifier = Modifier.weight(1f).heightIn(min = 48.dp)) {
                            Text(if (count == 1) "分享這一球" else "合成並分享")
                        }
                        OutlinedButton(onClick = { export.start(selected, HighlightDestination.Save) }, enabled = count > 0,
                            modifier = Modifier.weight(1f).heightIn(min = 48.dp)) {
                            Text("儲存影片")
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun PointCard(
    point: HighlightVideo, checked: Boolean, selecting: Boolean, playing: Boolean,
    play: () -> Unit, choose: (Boolean) -> Unit,
) {
    val colors = MaterialTheme.colorScheme
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = MaterialTheme.shapes.medium,
        color = if (playing) colors.surfaceContainerHigh else colors.surfaceContainer,
        border = if (playing) BorderStroke(1.dp, colors.outline) else null,
        shadowElevation = if (colors.surface.luminance() > 0.5f) 2.dp else 0.dp,
    ) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 4.dp, vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically) {
            Row(Modifier.weight(1f).heightIn(min = 54.dp).toggleable(checked, enabled = selecting,
                role = Role.Checkbox, onValueChange = choose).padding(horizontal = 8.dp),
                verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Checkbox(checked = checked, onCheckedChange = null, enabled = selecting)
                Column(Modifier.weight(1f).padding(vertical = 6.dp), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                    Text(point.label, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Subtext("原片剪輯 ${sourceWindow(point.start, point.end)}")
                        point.score?.let { score ->
                            Text("精彩度 ${shortDecimal(score)}", color = colors.onSurface,
                                style = MaterialTheme.typography.bodyMedium.copy(fontFeatureSettings = "tnum"))
                        }
                    }
                    Subtext("回合 ${sourceWindow(point.rallyStart, point.rallyEnd)}")
                    PointPadding(point)
                }
            }
            IconButton(onClick = play, modifier = Modifier.semantics { contentDescription = "播放${point.label}" }) {
                Glyph(Mark.Play)
            }
        }
    }
}

@Composable
private fun PointPadding(point: HighlightVideo) {
    val window = point.originalRallyWindow()
    val before = point.preContextSeconds ?: window?.let { it.startMs / 1_000.0 }
    val after = point.postContextSeconds ?: window?.let { (it.durationMs - it.endMs) / 1_000.0 }
    val colors = MaterialTheme.colorScheme
    val beforeLabel = before?.let { "${shortDecimal(it)} 秒" } ?: "未知"
    val afterLabel = after?.let { "${shortDecimal(it)} 秒" } ?: "未知"
    Column(Modifier.fillMaxWidth().padding(top = 3.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
        if (window != null && before != null && after != null) {
            Row(Modifier.fillMaxWidth().height(5.dp).clip(MaterialTheme.shapes.extraSmall)
                .semantics { contentDescription = "前置緩衝 $beforeLabel，後置緩衝 $afterLabel" }) {
                if (before > 0) Spacer(Modifier.weight(before.toFloat()).fillMaxHeight().background(colors.tertiary))
                Spacer(Modifier.weight((window.endMs - window.startMs) / 1_000f).fillMaxHeight().background(colors.outlineVariant))
                if (after > 0) Spacer(Modifier.weight(after.toFloat()).fillMaxHeight().background(colors.tertiary))
            }
        }
        Subtext("實際保留 · 前 $beforeLabel · 後 $afterLabel")
    }
}

internal fun recordingDateLabel(day: String?): String = day?.let { "錄影日期 $it" } ?: "錄影日期未知"

private fun sourceWindow(start: Double?, end: Double?): String {
    if (start == null || end == null) return "未知"
    fun timestamp(value: Double): String {
        val milliseconds = (value * 1000).roundToLong()
        return String.format(Locale.ROOT, "%d:%02d.%03d", milliseconds / 60_000,
            milliseconds / 1000 % 60, milliseconds % 1000)
    }
    return "${timestamp(start)}–${timestamp(end)}"
}

private fun shortDecimal(value: Double): String = DecimalFormat("0.###").format(value)

internal fun clockTime(seconds: Double): String {
    val total = seconds.toLong()
    return "${total / 60}:${(total % 60).toString().padStart(2, '0')}"
}
