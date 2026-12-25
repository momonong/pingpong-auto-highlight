package me.momonong.highlightcraft

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInWindow
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.*
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import java.util.Locale
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch

@Composable
internal fun CutEditor(film: Film, actions: CutActions, hinge: Fold?, close: (Boolean) -> Unit) {
    var sheet by remember { mutableStateOf<CutSheet?>(null) }
    var load by remember { mutableIntStateOf(0) }
    var busy by remember { mutableStateOf(false) }
    var issue by remember { mutableStateOf<String?>(null) }
    var active by rememberSaveable { mutableStateOf<String?>(null) }
    var filter by rememberSaveable { mutableIntStateOf(0) }
    var trim by rememberSaveable { mutableStateOf(false) }
    var left by rememberSaveable { mutableIntStateOf(-1) }
    var right by rememberSaveable { mutableIntStateOf(-1) }
    var editedRevision by rememberSaveable { mutableStateOf<String?>(null) }
    var confirm by remember { mutableStateOf(false) }
    var add by rememberSaveable { mutableStateOf(false) }
    val scope = rememberCoroutineScope()
    val current = sheet
    val original = current?.clips?.firstOrNull { it.id == active }
    val edited = original?.let { if (left < 0) it else it.copy(start = left, end = right) }
    val dirty = original != edited
    val kept = current?.clips.orEmpty().map { if (edited != null && it.id == edited.id) edited else it }.filter { it.decision == "keep" }
    val count = kept.size
    val keptTime = kept.sumOf { it.end - it.start }
    val listState = rememberLazyListState()
    val shown = remember(current, filter) { current?.clips.orEmpty().filter {
        when (filter) {
            1 -> it.decision == "pending"
            2 -> it.recommended
            3 -> it.decision == "keep"
            else -> true
        }
    } }
    fun choose(id: String?) {
        if (active != id) trim = false
        active = id
        left = -1
        right = -1
        editedRevision = null
    }
    fun edit(clip: CandidateCut) {
        left = clip.start
        right = clip.end
        editedRevision = current?.let { "${it.generation}/${it.revision}" }
    }
    fun report(e: Exception) {
        if (e is CancellationException) throw e
        issue = if (e is CraftApiException && e.statusCode == 409)
            "另一處已更新這場比賽。請重新載入後核對。"
        else e.message ?: "連線中斷，請重新載入並核對進度。"
    }
    LaunchedEffect(load) {
        try {
            val incoming = actions.loadOrSave(film, null)
            if (editedRevision != null && editedRevision != "${incoming.generation}/${incoming.revision}") {
                choose(null)
                issue = "已載入工作區最新的剪點，請核對變更。"
            }
            sheet = incoming
            if (incoming.clips.none { it.id == active }) choose(null)
        } catch (e: Exception) { report(e) }
    }
    fun save(change: CutEdit?, after: (CutSheet) -> Unit) {
        if (busy || current == null) return
        if (change == null) { after(current); return }
        busy = true
        issue = null
        scope.launch {
            try {
                val next = actions.loadOrSave(film, change)
                sheet = next
                choose(active)
                after(next)
            } catch (e: Exception) { report(e) }
            finally { busy = false }
        }
    }
    fun pendingEdit(): CutEdit? = if (dirty && edited != null)
        CutEdit(current, edited.id, edited.start, edited.end, edited.decision) else null
    fun back() {
        if (busy) return
        if (add) add = false
        else if (active == null) close(false)
        else save(pendingEdit()) { choose(null) }
    }
    BackHandler { back() }
    Surface(Modifier.fillMaxSize()) {
        Column(Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.safeDrawing)) {
            Row(Modifier.fillMaxWidth().padding(horizontal = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = ::back, enabled = !busy,
                    modifier = Modifier.semantics { contentDescription = if (edited == null) "返回比賽" else "所有候選" }) {
                    Glyph(Mark.Back)
                }
                Column(Modifier.weight(1f).padding(vertical = 6.dp)) {
                    Text(if (edited == null) "挑球剪輯" else "第 ${edited.number} 球 · ${edited.status}",
                        style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold,
                        maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Subtext(if (busy) "正在儲存…" else if (dirty) "剪點尚未儲存" else "保留 $count 球 · ${cutSeconds(keptTime)}")
                }
                Button(onClick = { save(pendingEdit()) { confirm = true } },
                    enabled = !busy && !add && count > 0 && (dirty || current?.revision != film.renderedRevision)) {
                    Text(if (count > 0 && !dirty && current?.revision == film.renderedRevision) "已輸出" else "輸出精華")
                }
            }
            HorizontalDivider()
            issue?.let { text ->
                Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(text, Modifier.weight(1f).semantics { liveRegion = LiveRegionMode.Polite },
                        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
                    TextButton(onClick = { issue = null; add = false; choose(null); sheet = null; load++ }) { Text("重新載入") }
                    if (current != null) TextButton(onClick = { issue = null; add = false; choose(null) }) { Text("捨棄修改") }
                }
            }
            if (current == null) {
                if (issue == null) LinearProgressIndicator(Modifier.fillMaxWidth())
            } else if (add) {
                AddCandidate(current.duration, busy, { add = false }) { time ->
                    val start = (time - 5000).coerceAtLeast(0)
                    val end = minOf(current.duration.toLong(), time.toLong() + 3000).toInt()
                    save(CutEdit(current, null, start, end, "pending")) { updated ->
                        add = false
                        filter = 0
                        choose(updated.clips.single { it.number == updated.clips.size }.id)
                        trim = true
                    }
                }
            } else if (edited == null) {
                Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(film.libraryTitle, Modifier.weight(1f), maxLines = 1, overflow = TextOverflow.Ellipsis)
                    TextButton(onClick = { add = true }, enabled = !busy) { Text("＋ 補一球") }
                }
                val pending = current.clips.count { it.decision == "pending" }
                Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf("全部 ${current.clips.size}", "待決定 $pending", "推薦與手錶", "已保留 $count")
                        .forEachIndexed { index, text ->
                            FilterChip(selected = filter == index, onClick = {
                                filter = index
                                scope.launch { listState.scrollToItem(0) }
                            }, label = { Text(text) })
                        }
                }
                if (shown.isEmpty()) Box(Modifier.padding(20.dp)) {
                    Subtext(if (current.clips.isEmpty()) "這場沒找到候選。可用原片時間補一球。" else "這個分類目前沒有片段。")
                }
                LazyColumn(Modifier.fillMaxWidth().weight(1f).semantics { contentDescription = "候選清單" },
                    state = listState, contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    items(shown, key = { it.id }) { row ->
                        Surface(onClick = { choose(row.id) }, enabled = !busy, shape = MaterialTheme.shapes.medium,
                            color = if (row.decision == "keep") MaterialTheme.colorScheme.secondaryContainer
                                else MaterialTheme.colorScheme.surfaceContainerLowest) {
                            Row(Modifier.fillMaxWidth().padding(14.dp), horizontalArrangement = Arrangement.spacedBy(12.dp),
                                verticalAlignment = Alignment.CenterVertically) {
                                Glyph(Mark.Play, size = 16.dp)
                                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                    Text("第 ${row.number} 球  ·  ${cutClock(row.start)}–${cutClock(row.end)}",
                                        style = MaterialTheme.typography.titleSmall)
                                    Subtext("${row.reason}  ·  ${cutSeconds(row.end - row.start)}")
                                }
                                Text(row.status, style = MaterialTheme.typography.labelLarge,
                                    color = if (row.decision == "keep") MaterialTheme.colorScheme.primary
                                        else MaterialTheme.colorScheme.onSurfaceVariant)
                            }
                        }
                    }
                }
            } else {
                val rows = remember(shown, edited.id, current) {
                    val ids = shown.mapTo(mutableSetOf()) { it.id }
                    current.clips.filter { it.id == edited.id || it.id in ids }
                }
                val index = rows.indexOfFirst { it.id == edited.id }
                val head = remember(edited.id) { mutableIntStateOf(-1) }
                val view: @Composable () -> Unit = {
                    key(current.generation, edited.id) {
                        CutPlayer(film, current, edited, actions) { head.intValue = it }
                    }
                }
                val commands: @Composable () -> Unit = {
                    CutTools(edited, current, busy, trim, dirty, { head.intValue }, ::edit, { trim = !trim },
                        previous = rows.getOrNull(index - 1), next = rows.getOrNull(index + 1),
                        navigate = { target -> save(pendingEdit()) { choose(target) } },
                        commit = { decision, advance ->
                            val next = rows.getOrNull(index + 1)
                            save(CutEdit(current, edited.id, edited.start, edited.end, decision)) {
                                if (advance) choose(next?.id)
                            }
                        })
                }
                CutLayout(hinge, view, commands)
            }
        }
    }
    if (current != null && confirm) {
        val overlap = kept.sortedBy { it.start }.zipWithNext().any { (a,b) -> a.end > b.start }
        AlertDialog(onDismissRequest = { confirm = false }, title = { Text("輸出 $count 球精華？") },
            text = { Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("共 ${cutSeconds(keptTime)}，依原片順序合成。未決定的片段不會列為不選。")
                if (overlap) Text("已選片段有重疊，交接處會重播同一段畫面。", color = MaterialTheme.colorScheme.error)
                if (film.renderedRevision != null) Text("這會更新上次手動輸出的版本。")
            } },
            dismissButton = { TextButton(onClick = { confirm = false }) { Text("再看看") } },
            confirmButton = { Button(onClick = {
                confirm = false
                busy = true
                scope.launch {
                    try { actions.render(film, current); close(true) }
                    catch (e: Exception) { report(e) }
                    finally { busy = false }
                }
            }) { Text("確認輸出") } })
    }
}

@Composable
private fun AddCandidate(duration: Int, busy: Boolean, close: () -> Unit, insert: (Int) -> Unit) {
    var input by rememberSaveable { mutableStateOf("") }
    val time = parseCutTime(input, duration)
    Column(Modifier.fillMaxWidth().imePadding().verticalScroll(rememberScrollState())
        .padding(horizontal = 20.dp, vertical = 12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text("按原片時間補一球", style = MaterialTheme.typography.titleLarge)
        Text("輸入精彩畫面的時間，先取前 5 秒和後 3 秒，再調整剪點。")
        OutlinedTextField(value = input, onValueChange = { input = it }, singleLine = true,
            modifier = Modifier.fillMaxWidth(), enabled = !busy,
            isError = input.isNotEmpty() && time == null, label = { Text("分:秒，例如 40:21") },
            supportingText = { Text("原片全長 ${cutClock(duration)}") })
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp, Alignment.End)) {
            TextButton(onClick = close, enabled = !busy) { Text("取消") }
            Button(onClick = { time?.let(insert) }, enabled = !busy && time != null) { Text("新增候選") }
        }
    }
}

@Composable
private fun CutLayout(hinge: Fold?, video: @Composable () -> Unit, tools: @Composable () -> Unit) {
    var origin by remember { mutableStateOf(Offset.Zero) }
    BoxWithConstraints(Modifier.fillMaxSize().onGloballyPositioned { origin = it.positionInWindow() }) {
        val density = LocalDensity.current
        val at = with(density) { ((hinge?.startPx ?: 0) - (if (hinge?.vertical == true) origin.x else origin.y)).toDp() }
        val gap = with(density) { ((hinge?.endPx ?: 0) - (hinge?.startPx ?: 0)).coerceAtLeast(0).toDp() }
        val vertical = hinge?.vertical == true && at >= 280.dp && maxWidth - at - gap >= 280.dp
        val tabletop = hinge?.vertical == false && at >= 172.dp && maxHeight - at - gap >= 150.dp
        val wide = vertical || !tabletop && maxWidth >= 620.dp
        val panelWidth = if (vertical) at else maxWidth * .5f
        val panelHeight = if (tabletop) at else minOf(maxWidth * 9 / 16 + 96.dp, maxHeight * .54f)
        if (wide) Row(Modifier.fillMaxSize()) {
            Box(Modifier.width(panelWidth)) { video() }
            Spacer(Modifier.width(if (vertical) gap else 0.dp))
            Box(Modifier.weight(1f)) { tools() }
        } else Column(Modifier.fillMaxSize()) {
            Box(Modifier.fillMaxWidth().height(panelHeight)) { video() }
            Spacer(Modifier.height(if (tabletop) gap else 0.dp))
            Box(Modifier.weight(1f)) { tools() }
        }
    }
}

@Composable
private fun CutTools(
    clip: CandidateCut, sheet: CutSheet, busy: Boolean, trim: Boolean, dirty: Boolean,
    head: () -> Int, edit: (CandidateCut) -> Unit, toggle: () -> Unit,
    previous: CandidateCut?, next: CandidateCut?, navigate: (String?) -> Unit, commit: (String, Boolean) -> Unit,
) {
    val buttons = PaddingValues(horizontal = 4.dp, vertical = 10.dp)
    val row = Modifier.fillMaxWidth()
    val gap = Arrangement.spacedBy(8.dp)
    val colors = MaterialTheme.colorScheme
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 12.dp, vertical = 4.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(row, verticalAlignment = Alignment.CenterVertically, horizontalArrangement = gap) {
            Column(Modifier.weight(1f)) {
                val score = clip.score?.let { String.format(Locale.ROOT, " · 分數 %.2f", it) }.orEmpty()
                Text(clip.reason + score, style = MaterialTheme.typography.titleSmall)
                if (clip.coreStart != null && clip.coreEnd != null) {
                    Subtext("偵測區間 " + cutClock(clip.coreStart) + "–" + cutClock(clip.coreEnd))
                }
                Subtext("剪輯範圍 ${cutClock(clip.start)}–${cutClock(clip.end)}  ·  ${cutSeconds(clip.end - clip.start)}")
            }
            TextButton(onClick = toggle, contentPadding = buttons, enabled = !busy) {
                Text(if (trim) "收合剪點" else "調整剪點")
            }
        }
        if (trim) {
            Surface(color = colors.surfaceContainer, shape = MaterialTheme.shapes.medium) {
                Column(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 4.dp)) {
                    listOf(true, false).forEach { left ->
                        val name = if (left) "起點" else "終點"
                        val value = if (left) clip.start else clip.end
                        Row(row, verticalAlignment = Alignment.CenterVertically) {
                            Text("$name  ${cutClock(value)}", Modifier.weight(1f),
                                style = MaterialTheme.typography.titleSmall)
                            TextButton(onClick = { edit(clip.trim(sheet, left, head())) },
                                enabled = !busy && head() in clip.start..clip.end) { Text("用目前位置設為$name") }
                        }
                        Row(row, horizontalArrangement = gap) {
                            for (step in listOf(-1000, -100, 100, 1000)) {
                                val change = clip.trim(sheet, left, value + step)
                                val label = when (step) { -1000 -> "−1"; -100 -> "−0.1"; 100 -> "+0.1"; else -> "+1" }
                                val action = if (step < 0) "提前" else "延後"
                                OutlinedButton(onClick = { edit(change) }, enabled = !busy && change != clip,
                                    modifier = Modifier.weight(1f).heightIn(min = 48.dp).semantics {
                                        contentDescription = name + action + cutSeconds(kotlin.math.abs(step))
                                    }, contentPadding = buttons) { Text(label) }
                            }
                        }
                    }
                    Row(row, horizontalArrangement = gap, verticalAlignment = Alignment.CenterVertically) {
                        TextButton(onClick = { edit(clip.copy(start = clip.originalStart, end = clip.originalEnd)) },
                            enabled = !busy, modifier = Modifier.weight(1f), contentPadding = buttons) { Text("還原剪點") }
                        FilledTonalButton(onClick = { commit(clip.decision, false) }, enabled = !busy && dirty,
                            modifier = Modifier.weight(1f), contentPadding = buttons) { Text("儲存剪點") }
                    }
                }
            }
        }
        Row(row, horizontalArrangement = gap) {
            OutlinedButton(onClick = { commit("reject", true) }, enabled = !busy,
                modifier = Modifier.weight(1f).heightIn(min = 52.dp), contentPadding = buttons) { Text("不選") }
            Button(onClick = { commit("keep", true) }, enabled = !busy,
                modifier = Modifier.weight(1.7f).heightIn(min = 52.dp), contentPadding = buttons) {
                Text(if (next == null) "保留並返回" else "保留並看下一球")
            }
        }
        Row(row, horizontalArrangement = gap) {
            TextButton(onClick = { navigate(previous?.id) }, enabled = !busy && previous != null,
                modifier = Modifier.weight(1f), contentPadding = buttons) { Text("上一球") }
            TextButton(onClick = { navigate(null) }, enabled = !busy,
                modifier = Modifier.weight(1f), contentPadding = buttons) { Text("回清單") }
            TextButton(onClick = { navigate(next?.id) }, enabled = !busy && next != null,
                modifier = Modifier.weight(1f), contentPadding = buttons) { Text("下一球") }
        }
        if (clip.decision != "pending") TextButton(onClick = { commit("pending",false) },
            enabled = !busy, modifier = row) { Text("改回待決定") }
        Subtext(if (trim) "單位為秒。切換片段會儲存剪點。"
            else "上一球、下一球只切換畫面，不改選擇。可隨時回來修改。")
    }
}
