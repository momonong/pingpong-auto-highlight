package me.momonong.highlightcraft

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInWindow
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.*
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.io.File
import androidx.lifecycle.repeatOnLifecycle
import kotlinx.coroutines.delay

internal data class StudioActions(
    val pick: () -> Unit = {},
    val connect: (String, String, String) -> Unit = { _, _, _ -> },
    val connectCloud: (String, CharArray) -> Unit = { _, _ -> },
    val verifyCloudCode: (CharArray, Boolean) -> Unit = { _, _ -> },
    val requestCloudCode: (PCloudCodeDelivery) -> Unit = {},
    val cancelCloudLogin: () -> Unit = {},
    val disconnect: () -> Unit = {},
    val refresh: () -> Unit = {},
    val submit: (String) -> Unit = {},
    val remove: (String) -> Unit = {},
    val discard: (String) -> Unit = {},
    val transfer: (String, Boolean) -> Unit = { _, _ -> },
    val importLink: (String) -> Unit = {},
    val offerLink: (String?) -> Unit = {},
    val openedDrive: () -> Unit = {},
    val acknowledge: () -> Unit = {},
    val consumedSuggestion: () -> Unit = {},
    val workspace: () -> Unit = {},
    val preview: suspend (Film, (Long, Long?) -> Unit) -> File = { f, _ -> requireNotNull(f.file) },
)

@Composable internal fun StudioApp(state: StudioState, hinge: Fold?, act: StudioActions) {
    var settings by rememberSaveable { mutableStateOf(false) }
    var selected by rememberSaveable { mutableStateOf<String?>(null) }
    var previewKey by rememberSaveable { mutableStateOf<String?>(null) }
    var driveEditor by rememberSaveable { mutableStateOf(false) }
    var returnAfterLogin by rememberSaveable { mutableStateOf(false) }
    val listState = rememberLazyListState()
    val snackbar = remember { SnackbarHostState() }
    val selectedFilm = state.films.firstOrNull { it.key == selected }
    LaunchedEffect(state.suggestedKey) {
        state.suggestedKey?.let { selected = it; settings = false; driveEditor = false; act.consumedSuggestion() }
    }
    LaunchedEffect(state.openSharedDrive) {
        if (state.openSharedDrive) { settings = false; driveEditor = true; act.openedDrive() }
    }
    LaunchedEffect(state.session) {
        if (state.session != null && returnAfterLogin) { settings = false; returnAfterLogin = false }
    }
    LaunchedEffect(state.completedJobs, selected) {
        state.completedJobs[selected]?.let { selected = it }
    }
    val visibleMessage = state.error ?: state.message
    LaunchedEffect(visibleMessage) {
        if (visibleMessage != null) { snackbar.showSnackbar(visibleMessage, "關閉"); act.acknowledge() }
    }
    val lifecycle = androidx.lifecycle.compose.LocalLifecycleOwner.current
    val refresh by rememberUpdatedState(act.refresh)
    val active = state.films.any { it.source != Source.Draft && !it.error &&
        (it.action == Action.Pause || it.fraction != 1f && it.source in setOf(Source.Drive, Source.Job)) }
    LaunchedEffect(state.session, lifecycle, active) {
        if (state.session != null) lifecycle.lifecycle.repeatOnLifecycle(androidx.lifecycle.Lifecycle.State.STARTED) {
            while (true) { refresh(); delay(if (active) 8_000 else 60_000) }
        }
    }
    val colors = MaterialTheme.colorScheme
    Surface(color=colors.background, modifier=Modifier.fillMaxSize()) {
        Column(Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.safeDrawing)) {
            Row(Modifier.fillMaxWidth().heightIn(min=58.dp).padding(horizontal=12.dp),
                verticalAlignment=Alignment.CenterVertically) {
                Row(Modifier.weight(1f).padding(start=8.dp), horizontalArrangement=Arrangement.spacedBy(10.dp),
                    verticalAlignment=Alignment.CenterVertically) {
                    Icon(
                        painterResource(R.drawable.highlightcraft_mark),
                        contentDescription = null,
                        modifier = Modifier.size(28.dp),
                    )
                    Text("HighlightCraft", fontSize=20.sp, fontWeight=FontWeight.SemiBold, letterSpacing=(-0.7).sp)
                }
                TextButton(onClick={ settings = !settings }, modifier=Modifier.heightIn(min=48.dp)) {
                    Glyph(if (settings) Mark.Folder else Mark.Settings, size=19.dp)
                    Spacer(Modifier.width(8.dp))
                    Text(if (settings) "影片庫" else "設定")
                }
            }
            HorizontalDivider(color=colors.outlineVariant)
            BoxWithConstraints(Modifier.fillMaxSize()) {
                var origin by remember { mutableStateOf(Offset.Zero) }
                val density = LocalDensity.current
                val hingeStart = with(density) { ((hinge?.startPx ?: 0) - (if (hinge?.vertical == true) origin.x else origin.y)).toDp() }
                val seam = with(density) { ((hinge?.endPx ?: 0) - (hinge?.startPx ?: 0)).coerceAtLeast(0).toDp() }
                val minimumPane = if (density.fontScale >= 1.65f) 310.dp else 268.dp
                val verticalFold = hinge?.vertical == true && hingeStart >= minimumPane && maxWidth-hingeStart-seam >= minimumPane
                val tabletop = hinge?.vertical == false && hingeStart >= 136.dp && maxHeight-hingeStart-seam >= 160.dp
                val dual = verticalFold || (maxWidth >= 620.dp && maxWidth >= minimumPane*2 && !tabletop)
                val leftWidth = if (verticalFold) hingeStart else (maxWidth * 0.47f).coerceIn(minimumPane, 480.dp)
                BackHandler(settings || driveEditor || (!dual && !tabletop && selectedFilm != null)) {
                    when { settings -> settings = false; driveEditor -> { driveEditor = false; act.offerLink(null) }; else -> selected = null }
                }
                Box(Modifier.fillMaxSize().onGloballyPositioned { origin = it.positionInWindow() }) {
                    val pickRow: (String) -> Unit = { selected = it; driveEditor = false }
                    val openSettings = { returnAfterLogin = true; settings = true }
                    val pickDrive = { driveEditor = true; act.offerLink("") }
                    val detail: @Composable (Boolean) -> Unit = { back ->
                        when {
                            driveEditor -> DrivePane(state, act, openSettings) { driveEditor = false; act.offerLink(null) }
                            selectedFilm != null -> FilmDetail(selectedFilm, state, act, openSettings,
                                { previewKey = selectedFilm.key }, if (back) ({ selected = null }) else null)
                            else -> DestinationPane(state, openSettings, act.workspace)
                        }
                    }
                    if (settings) SettingsPane(state, act, startWorkspace = driveEditor && state.session == null) { settings = false }
                    else if (tabletop) {
                        Column(Modifier.fillMaxSize()) {
                            Box(Modifier.fillMaxWidth().height(hingeStart)) { detail(false) }
                            Spacer(Modifier.height(seam))
                            HorizontalDivider(color=colors.outlineVariant)
                            FilmLibrary(state, act, listState, selected, pickRow, pickDrive, openSettings, true)
                        }
                    } else if (dual) {
                        Row(Modifier.fillMaxSize()) {
                            Box(Modifier.width(leftWidth).fillMaxHeight()) {
                                FilmLibrary(state, act, listState, selected, pickRow, pickDrive, openSettings, true)
                            }
                            Spacer(Modifier.width(seam))
                            VerticalDivider(color=colors.outlineVariant)
                            Surface(Modifier.weight(1f).fillMaxHeight(), color=colors.surfaceContainerLowest) { detail(false) }
                        }
                    } else if (selectedFilm != null || driveEditor) detail(true)
                    else FilmLibrary(state, act, listState, null, pickRow, pickDrive, openSettings, false)
                    SnackbarHost(snackbar, Modifier.align(Alignment.BottomCenter).padding(12.dp))
                }
            }
        }
    }
    val playing = state.films.firstOrNull { it.key == previewKey }
    if (playing != null) Playback(playing, act.preview) { previewKey = null }
}

@Composable private fun FilmLibrary(state: StudioState, act: StudioActions,
    list: androidx.compose.foundation.lazy.LazyListState, selected: String?,
    select: (String) -> Unit, openDrive: () -> Unit, settings: () -> Unit, companion: Boolean) {
    val c = MaterialTheme.colorScheme
    LazyColumn(state=list, modifier=Modifier.fillMaxSize(), contentPadding=PaddingValues(start=20.dp,end=20.dp,top=22.dp,bottom=32.dp),
        verticalArrangement=Arrangement.spacedBy(10.dp)) {
        item {
            Row(Modifier.fillMaxWidth(), verticalAlignment=Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("我的影片", Modifier.semantics { heading() },
                        style=MaterialTheme.typography.headlineMedium, fontWeight=FontWeight.SemiBold)
                    state.session?.let { Subtext(it.displayName) }
                }
                if (state.session != null) IconButton(onClick=act.refresh, enabled=!state.refreshing,
                    modifier=Modifier.semantics { contentDescription = "重新整理影片" }) { Glyph(Mark.Refresh) }
            }
            Spacer(Modifier.height(14.dp))
            Button(onClick=act.pick, enabled=state.initialized && state.receiving == null,
                modifier=Modifier.fillMaxWidth().heightIn(min=52.dp)) {
                Glyph(Mark.Folder, size=20.dp); Spacer(Modifier.width(10.dp)); Text("選取手機影片")
            }
            if (state.session != null && state.session.cloud == null) TextButton(onClick=openDrive, modifier=Modifier.fillMaxWidth().heightIn(min=48.dp)) {
                Glyph(Mark.Cloud, size=19.dp); Spacer(Modifier.width(8.dp)); Text("匯入 Google Drive 連結")
            }
        }
        if (!companion && state.session == null) item {
            Surface(shape=RoundedCornerShape(8.dp), color=c.surfaceContainer, onClick=settings) {
                Row(Modifier.fillMaxWidth().padding(16.dp), verticalAlignment=Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) { SectionTitle("登入 pCloud"); Subtext(CLOUD_FOLDER_LABEL) }
                    Glyph(Mark.Chevron,size=16.dp)
                }
            }
        }
        state.receiving?.let { item { Subtext(it); LinearProgressIndicator(Modifier.fillMaxWidth(),color=c.secondary) } }
        state.syncError?.let { item { Text(it, color=c.error, style=MaterialTheme.typography.bodyMedium)
            TextButton(onClick=settings) { Text("查看連線設定") } } }
        if (!state.initialized) item { Subtext("正在讀取手機上的影片…") }
        else if (state.films.isEmpty()) item {
            Spacer(Modifier.height(8.dp)); SectionTitle("影片清單")
            Spacer(Modifier.height(14.dp))
            Subtext(if (state.session != null) "這個帳號還沒有影片。選取一場比賽，或從相簿分享給 HighlightCraft。"
                else "選一支影片，或在相簿點「分享」並選擇 HighlightCraft。待上傳的影片會放在這裡。")
        }
        val groups = listOf("待上傳" to setOf(Source.Draft), "傳送紀錄" to setOf(Source.Transfer,Source.Drive),
            "雲端原片" to setOf(Source.Cloud),
            "最近剪輯" to setOf(Source.Job))
        for ((heading, sources) in groups) {
            val group = state.films.filter { it.source in sources }
            if (group.isNotEmpty()) {
                item(key="group-$heading") {
                    Spacer(Modifier.height(6.dp))
                    Row(verticalAlignment=Alignment.CenterVertically, horizontalArrangement=Arrangement.spacedBy(8.dp)) {
                        SectionTitle(heading); Subtext(group.size.toString())
                    }
                }
                items(group, key={ it.key }) { film ->
                    Surface(onClick={ select(film.key) }, shape=RoundedCornerShape(8.dp),
                        color=if (selected == film.key) c.surfaceContainerHigh else c.surfaceContainerLowest) {
                        Column(Modifier.fillMaxWidth().padding(horizontal=14.dp, vertical=12.dp)) {
                            Row(verticalAlignment=Alignment.CenterVertically, horizontalArrangement=Arrangement.spacedBy(10.dp)) {
                                if (film.file != null) FilmFrame(film.file, Modifier.size(width=54.dp,height=42.dp))
                                Column(Modifier.weight(1f)) {
                                    Text(film.title, maxLines=2, overflow=TextOverflow.Ellipsis, fontWeight=FontWeight.Medium)
                                    Text("${film.status} · ${film.caption}", style=MaterialTheme.typography.bodySmall,
                                        color=if (film.error) c.error else c.onSurfaceVariant)
                                }
                                Glyph(Mark.Chevron,size=14.dp,ink=c.onSurfaceVariant)
                            }
                            if (film.fraction != null && film.fraction in 0.00001f..0.99999f) {
                                Spacer(Modifier.height(10.dp)); Meter(film.fraction)
                            }
                        }
                    }
                }
            }
        }
    }
}
@Composable internal fun Meter(fraction: Float) {
    LinearProgressIndicator(progress={fraction},modifier=Modifier.fillMaxWidth().height(5.dp),
        color=MaterialTheme.colorScheme.secondary, trackColor=MaterialTheme.colorScheme.outlineVariant)
}
