package me.momonong.highlightcraft

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.selection.toggleable
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

@Composable internal fun HighlightLibrary(
    state: StudioState, list: LazyListState, selected: String?, choose: (String) -> Unit,
    settings: () -> Unit, library: () -> Unit, refresh: () -> Unit, earlier: () -> Unit,
) {
    val matches = state.films.filter { it.source == Source.Job && it.highlights.isNotEmpty() }
    LazyColumn(state = list, modifier = Modifier.fillMaxSize().semantics { contentDescription = "精華比賽清單" },
        contentPadding = PaddingValues(20.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        item {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("已剪好的比賽", Modifier.weight(1f).semantics { heading() },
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
                        Subtext("登入剪輯工作區，即可查看已完成的比賽、挑球並分享。")
                        OutlinedButton(onClick = settings) { Text("登入剪輯工作區") }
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
        items(matches, key = { it.key }) { film ->
            val points = film.highlights.count { it.kind == HighlightKind.Point }
            val hasReel = film.highlights.any { it.kind == HighlightKind.Reel }
            val summary = listOfNotNull(if (hasReel) "整場精華" else null,
                if (points > 0) "$points 段單球" else null).joinToString(" · ")
            Surface(onClick = { choose(film.key) }, shape = MaterialTheme.shapes.small,
                color = if (selected == film.key) MaterialTheme.colorScheme.secondaryContainer
                    else MaterialTheme.colorScheme.surfaceContainerLowest) {
                Row(Modifier.fillMaxWidth().padding(14.dp), verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text(film.title, maxLines = 2, overflow = TextOverflow.Ellipsis, fontWeight = FontWeight.Medium)
                        Subtext(summary)
                    }
                    Glyph(Mark.Chevron, size = 16.dp)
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
    film: Film, back: (() -> Unit)?, play: (HighlightVideo) -> Unit,
    chosen: List<String>, choose: (List<String>) -> Unit, export: HighlightExportAction,
) {
    val reel = film.highlights.firstOrNull { it.kind == HighlightKind.Reel }
    val points = film.highlights.filter { it.kind == HighlightKind.Point }
    val selected = points.filter { it.filename in chosen }.map { it.filename }
    val busy = export.progress != null
    Column(Modifier.fillMaxSize()) {
        LazyColumn(Modifier.weight(1f).fillMaxWidth(), contentPadding = PaddingValues(horizontal = 20.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)) {
            if (back != null) item {
                TextButton(onClick = back) { Glyph(Mark.Back, size = 16.dp); Spacer(Modifier.width(6.dp)); Text("返回比賽精華") }
            }
            item {
                Text(film.title, Modifier.semantics { heading() }, style = MaterialTheme.typography.headlineSmall,
                    fontWeight = FontWeight.SemiBold, maxLines = 3, overflow = TextOverflow.Ellipsis)
            }
            if (reel != null) item {
                Button(onClick = { play(reel) }, modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp)) {
                    Glyph(Mark.Play, size = 16.dp); Spacer(Modifier.width(8.dp)); Text("播放整場精華")
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    TextButton(onClick = { export.start(listOf(reel.filename), HighlightDestination.Share) }, enabled = !busy) {
                        Text("分享整場精華")
                    }
                    TextButton(onClick = { export.start(listOf(reel.filename), HighlightDestination.Save) }, enabled = !busy) {
                        Text("儲存整場精華")
                    }
                }
            }
            item {
                HorizontalDivider()
                Spacer(Modifier.height(12.dp))
                SectionTitle("逐球挑選")
                if (points.isEmpty()) Subtext("這場比賽只有整場精華。")
            }
            items(points, key = { it.filename }) { point ->
                val checked = point.filename in selected
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Row(Modifier.weight(1f).heightIn(min = 52.dp).toggleable(checked, enabled = !busy, role = Role.Checkbox) {
                        choose(if (it) selected + point.filename else selected - point.filename)
                    }, verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        Checkbox(checked = checked, onCheckedChange = null)
                        Column {
                            Text(point.label, fontWeight = FontWeight.Medium)
                            if (point.start != null && point.end != null) {
                                Subtext("原片 ${clockTime(point.start)}–${clockTime(point.end)}")
                            }
                        }
                    }
                    IconButton(onClick = { play(point) },
                        modifier = Modifier.semantics { contentDescription = "播放${point.label}" }) { Glyph(Mark.Play) }
                }
                HorizontalDivider()
            }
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

private fun clockTime(seconds: Double): String {
    val total = seconds.toLong()
    return "${total / 60}:${(total % 60).toString().padStart(2, '0')}"
}
