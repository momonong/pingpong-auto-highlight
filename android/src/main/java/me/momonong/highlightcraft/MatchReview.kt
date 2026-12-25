package me.momonong.highlightcraft

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import java.text.DecimalFormat
import kotlin.math.roundToInt

@Composable
internal fun HighlightReview(
    film: Film, state: StudioState, act: StudioActions, back: () -> Unit,
    showTechnical: Boolean, setTechnical: (Boolean) -> Unit, openLayout: () -> Unit, reelPlaybackAction: Boolean,
    play: (HighlightVideo) -> Unit, chosen: List<String>, choose: (List<String>) -> Unit,
    export: HighlightExportAction, spacing: Dp, playing: HighlightVideo?, pointCardsFirst: Boolean,
    openCandidates: () -> Unit = {},
) {
    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(horizontal = spacing), verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClick = back, modifier = Modifier.semantics { contentDescription = "返回比賽精華" }) {
                Glyph(Mark.Back)
            }
            Column(Modifier.weight(1f).padding(vertical = 4.dp)) {
                Text(film.title, Modifier.semantics { heading() },
                    style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                Subtext(recordingDateLabel(film.recordingDate))
            }
            if (film.candidateCount != null && act.cuts != null) {
                TextButton(onClick = openCandidates) { Text("挑球剪輯") }
            }
            IconButton(onClick = openLayout, modifier = Modifier.semantics { contentDescription = "版面設定" }) {
                Glyph(Mark.Settings)
            }
        }
        SecondaryTabRow(selectedTabIndex = if (showTechnical) 1 else 0) {
            Tab(selected = !showTechnical, onClick = { setTechnical(false) }, text = { Text("精華") })
            Tab(selected = showTechnical, onClick = { setTechnical(true) }, text = { Text("技術資料") })
        }
        if (showTechnical) {
            MatchMetadata(film, state, act, spacing)
        } else {
            HighlightMatch(film, play, chosen, choose, export, spacing, reelPlaybackAction, playing, pointCardsFirst)
        }
    }
}

@Composable
private fun MatchMetadata(film: Film, state: StudioState, act: StudioActions, spacing: Dp) {
    val technical = film.technical
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(spacing),
        verticalArrangement = Arrangement.spacedBy(spacing / 2)) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.weight(1f)) { SectionTitle("剪輯工作") }
            IconButton(onClick = act.refresh, enabled = state.workspaceSession != null && !state.refreshing,
                modifier = Modifier.semantics { contentDescription = "重新整理比賽資料" }) { Glyph(Mark.Refresh) }
        }
        MatchFact("剪輯狀態", film.status)
        if (state.refreshing) Subtext("正在同步工作區…")
        state.syncError?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        if (technical != null) {
            technical.sourceSeconds?.let { MatchFact("原片長度", clockTime(it)) }
            technical.reelSeconds?.let { MatchFact("整場精華長度", clockTime(it)) }
            technical.pointCount?.let { MatchFact("精華球數", it.toString()) }
            if (technical.width != null && technical.height != null) {
                MatchFact("成品解析度", "${technical.width} × ${technical.height}")
            }
            technical.framesPerSecond?.let { MatchFact("成品影格率", "${DecimalFormat("0.###").format(it)} fps") }
            technical.algorithm?.let { MatchFact("剪輯演算法", it) }
        } else {
            Subtext("這筆工作尚未回傳剪輯技術資料。")
        }
        if (state.workspaceSession != null) {
            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
            ArchiveDetail(film, state, act)
        }
    }
}

@Composable
private fun MatchFact(label: String, value: String) {
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Subtext(label)
        Text(value, style = MaterialTheme.typography.bodyMedium)
    }
}

@Composable
internal fun ArchiveDetail(film: Film, state: StudioState, act: StudioActions) {
    val archive = film.archive
    val colors = MaterialTheme.colorScheme
    SectionTitle("Google Drive 原片")
    if (archive == null) {
        Subtext(when {
            state.syncError != null -> "目前無法核對這支原片的歸檔狀態。"
            state.refreshing -> "正在查詢原片歸檔狀態…"
            state.driveArchiveEnabled == false -> "目前工作區帳號未開啟自動歸檔。"
            else -> "工作區尚未回傳這支原片的歸檔紀錄。"
        })
        return
    }
    Text(archive.status.label, color = if (archive.status == CraftArchiveStatus.Failed) colors.error else colors.onSurface)
    if (state.syncError != null) Subtext("這是上次同步收到的歸檔狀態。")
    archive.filename?.let { MatchFact("Drive 檔名", it) }
    val uploadId = film.archiveUploadId
    if (archive.status == CraftArchiveStatus.Failed && uploadId != null) {
        OutlinedButton(onClick = { act.retryArchive(uploadId) }, enabled = state.retryingArchive == null,
            modifier = Modifier.heightIn(min = 48.dp)) { Text("重試歸檔") }
    }
    if (archive.status == CraftArchiveStatus.Archived) {
        archive.viewUrl?.let { url ->
            TextButton(onClick = { act.openArchive(url) }, modifier = Modifier.heightIn(min = 48.dp)) {
                Text("在 Drive 查看原片")
            }
        }
    }
}

@Composable
internal fun ReviewPlayer(
    film: Film, video: HighlightVideo?, active: Boolean, act: StudioActions, spacing: Dp,
    widthFraction: Float, originalRally: Boolean, selectOriginal: (Boolean) -> Unit,
    play: (HighlightVideo) -> Unit, close: () -> Unit,
) {
    val rallyWindow = video?.originalRallyWindow()
    Column(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.surface)
        .semantics { contentDescription = "比賽播放器" }.padding(spacing),
        horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(if (active) video?.label ?: "剪輯播放" else "播放器",
                Modifier.weight(1f).semantics { heading() }, style = MaterialTheme.typography.titleMedium)
            if (active) TextButton(onClick = close, modifier = Modifier.heightIn(min = 48.dp)) { Text("關閉播放器") }
        }
        if (active) {
            Box(Modifier.weight(1f, fill = false).fillMaxWidth(), contentAlignment = Alignment.TopCenter) {
                PlaybackSurface(film, video, act.preview, widthFraction,
                    rallyWindow.takeIf { originalRally })
            }
            if (rallyWindow != null) {
                SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth(widthFraction)) {
                    listOf("原回合", "重剪緩衝版").forEachIndexed { index, label ->
                        SegmentedButton(selected = originalRally == (index == 0),
                            onClick = { selectOriginal(index == 0) },
                            shape = SegmentedButtonDefaults.itemShape(index, count = 2),
                            modifier = Modifier.heightIn(min = 48.dp)) { Text(label) }
                    }
                }
            }
        } else {
            val first = film.highlights.firstOrNull()
            if (first != null) {
                Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.TopCenter) {
                    PlaybackFrame(widthFraction) {
                        Box(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.surfaceContainer),
                            contentAlignment = Alignment.Center) {
                            Button(onClick = { play(first) }, modifier = Modifier.heightIn(min = 48.dp)) {
                                Glyph(Mark.Play, size = 16.dp)
                                Spacer(Modifier.width(8.dp))
                                Text("播放${first.label}")
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
internal fun ReviewLayoutDialog(
    width: Int, spacing: Int, text: Int, setWidth: (Int) -> Unit,
    setSpacing: (Int) -> Unit, setText: (Int) -> Unit, close: () -> Unit,
) {
    AlertDialog(onDismissRequest = close, title = { Text("版面設定") }, text = {
        Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            LayoutSlider("播放區寬度", listOf("較窄", "標準", "較寬"), width, setWidth)
            LayoutSlider("間距", listOf("緊湊", "標準", "寬鬆"), spacing, setSpacing)
            LayoutSlider("文字大小", listOf("跟隨系統", "放大 10%", "放大 20%"), text, setText)
        }
    }, confirmButton = { TextButton(onClick = close) { Text("完成") } })
}

@Composable
private fun LayoutSlider(label: String, choices: List<String>, value: Int, change: (Int) -> Unit) {
    Text(label, style = MaterialTheme.typography.titleSmall)
    Slider(value = value.toFloat(), onValueChange = { change(it.roundToInt()) },
        valueRange = 0f..2f, steps = 1, modifier = Modifier.semantics { contentDescription = label })
    Subtext(choices[value])
}
