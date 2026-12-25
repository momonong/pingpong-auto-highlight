package me.momonong.highlightcraft

import android.graphics.Bitmap
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.*
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.io.File
import androidx.core.content.edit
import androidx.lifecycle.repeatOnLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import kotlinx.coroutines.delay

internal data class StudioActions(
    val pick: () -> Unit = {},
    val saveToDrive: (List<String>) -> Unit = {},
    val connect: (String, String, String) -> Unit = { _, _, _ -> },
    val connectCloud: (String, CharArray) -> Unit = { _, _ -> },
    val verifyCloudCode: (CharArray, Boolean) -> Unit = { _, _ -> },
    val requestCloudCode: (PCloudCodeDelivery) -> Unit = {},
    val cancelCloudLogin: () -> Unit = {},
    val disconnect: () -> Unit = {},
    val phoneLogin: () -> Unit = {},
    val openPhoneApproval: () -> Unit = {},
    val cancelPhoneLink: () -> Unit = {},
    val expireSession: () -> Unit = {},
    val refresh: () -> Unit = {},
    val submit: (String) -> Unit = {},
    val submitBatch: (List<String>) -> Unit = {},
    val retryArchive: (String) -> Unit = {},
    val openArchive: (String) -> Unit = {},
    val remove: (String) -> Unit = {},
    val discard: (String) -> Unit = {},
    val transfer: (String, Boolean) -> Unit = { _, _ -> },
    val importLink: (String) -> Unit = {},
    val offerLink: (String?) -> Unit = {},
    val openedDrive: () -> Unit = {},
    val acknowledge: () -> Unit = {},
    val consumedSuggestion: () -> Unit = {},
    val workspace: () -> Unit = {},
    val thumbnail: suspend (Film) -> Bitmap? = { null },
    val preview: suspend (Film, HighlightVideo?, (Long, Long?) -> Unit) -> PlaybackMedia = { f, _, _ ->
        PlaybackMedia(requireNotNull(f.file))
    },
    val exportHighlights: suspend (Film, List<String>, HighlightDestination, (String) -> Unit) -> Unit = { _, _, _, _ -> },
    val earlierJobs: () -> Unit = {},
    val cuts: CutActions? = null,
)

@Composable internal fun StudioApp(
    state: StudioState, hinge: Fold?, act: StudioActions, updater: UpdateViewModel = viewModel(),
) {
    var updateOpen by rememberSaveable { mutableStateOf(false) }
    var updateLogin by rememberSaveable { mutableStateOf(false) }
    val openUpdate = { updateOpen = true; updater.openPrompt() }
    val layoutPrefs = LocalContext.current.getSharedPreferences("review_layout", android.content.Context.MODE_PRIVATE)
    var playerWidth by remember { mutableIntStateOf(layoutPrefs.getInt("playerWidth", 1).coerceIn(0, 2)) }
    var reviewSpacing by remember { mutableIntStateOf(layoutPrefs.getInt("spacing", 1).coerceIn(0, 2)) }
    var reviewText by remember { mutableIntStateOf(layoutPrefs.getInt("text", 0).coerceIn(0, 2)) }
    var reviewLayoutOpen by rememberSaveable { mutableStateOf(false) }
    var settings by rememberSaveable { mutableStateOf(false) }
    var selected by rememberSaveable { mutableStateOf<String?>(null) }
    var highlights by rememberSaveable { mutableStateOf(false) }
    var editing by rememberSaveable(state.workspaceSession?.userId, state.workspaceSession?.base) {
        mutableStateOf(false)
    }
    var previewKey by rememberSaveable { mutableStateOf<String?>(null) }
    var previewName by rememberSaveable { mutableStateOf<String?>(null) }
    var originalRally by rememberSaveable(previewKey, previewName) { mutableStateOf(false) }
    var driveEditor by rememberSaveable { mutableStateOf(false) }
    var returnAfterLogin by rememberSaveable { mutableStateOf(false) }
    val closeSettings = {
        if (updateLogin) {
            updateLogin = false
            returnAfterLogin = false
            updater.cancelReauthentication()
        }
        settings = false
    }
    val listState = rememberLazyListState()
    val highlightListState = rememberLazyListState()
    var filter by rememberSaveable { mutableStateOf<FilmStage?>(null) }
    val snackbar = remember { SnackbarHostState() }
    val selectedFilm = state.films.firstOrNull { it.key == selected }
    var chosen by rememberSaveable(state.workspaceSession?.base, state.workspaceSession?.userId, selected) {
        mutableStateOf<List<String>>(emptyList())
    }
    val currentMatch = selectedFilm?.takeIf { highlights && !settings }
    val playing = state.films.firstOrNull { it.key == previewKey }
    val video = playing?.highlights?.firstOrNull { it.filename == previewName }
    val validPlayback = playing != null && (previewName == null || video != null)
    val hasReviewPlayback = currentMatch != null && playing?.key == currentMatch.key && validPlayback
    var technical by rememberSaveable(state.workspaceSession?.base, state.workspaceSession?.userId, selected) {
        mutableStateOf(false)
    }
    val playerFilm by rememberUpdatedState(currentMatch)
    val playerVideo by rememberUpdatedState(video)
    val playerActive by rememberUpdatedState(hasReviewPlayback)
    val playerOriginalRally by rememberUpdatedState(originalRally)
    val selectPlayerOriginal by rememberUpdatedState<(Boolean) -> Unit> { originalRally = it }
    val playerActions by rememberUpdatedState(act)
    val playerSpacing by rememberUpdatedState(listOf(12.dp, 16.dp, 24.dp)[reviewSpacing])
    val requestedPlayerSize by rememberUpdatedState(playerWidth)
    val reviewPlayer = remember {
        movableContentOf<Boolean> { widthFixed ->
            playerFilm?.let { match ->
                ReviewPlayer(match, if (playerActive) playerVideo else null, playerActive,
                    playerActions, playerSpacing, if (widthFixed) listOf(0.8f, 0.9f, 1f)[requestedPlayerSize] else 1f,
                    originalRally = playerOriginalRally, selectOriginal = selectPlayerOriginal,
                    play = { clip -> previewName = clip.filename; previewKey = match.key },
                    close = { previewKey = null })
            }
        }
    }
    val exportAction = key(state.workspaceSession?.base, state.workspaceSession?.userId, currentMatch?.key) {
        rememberHighlightExport(currentMatch, act.exportHighlights)
    }
    LaunchedEffect(state.suggestedKey) {
        state.suggestedKey?.let { editing = false; selected = it; highlights = false; settings = false; driveEditor = false; previewKey = null; act.consumedSuggestion() }
    }
    LaunchedEffect(state.openSharedDrive) {
        if (state.openSharedDrive) { editing = false; highlights = false; settings = false; previewKey = null; driveEditor = true; act.openedDrive() }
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
    val active = state.films.any {
        it.archive?.status?.isWorking == true || it.stage == FilmStage.Working && !it.error
    }
    LaunchedEffect(state.session, lifecycle, active) {
        if (state.session != null) lifecycle.lifecycle.repeatOnLifecycle(androidx.lifecycle.Lifecycle.State.STARTED) {
            while (true) { refresh(); delay(if (active) 8_000 else 60_000) }
        }
    }
    val colors = MaterialTheme.colorScheme
    val openEditor = { previewKey = null; editing = true }
    if (editing && selectedFilm?.candidateCount != null && state.workspaceSession != null && act.cuts != null) {
        key(state.workspaceSession?.base, state.workspaceSession?.userId, selectedFilm.key) {
            CutEditor(selectedFilm, act.cuts, hinge, close = { submitted ->
                editing = false
                if (submitted || highlights && selectedFilm.highlights.isEmpty()) selected = null
                if (submitted) highlights = false
            })
        }
        return
    }
    LaunchedEffect(selectedFilm?.key, selectedFilm?.candidateCount, editing) {
        if (editing && state.initialized && !state.refreshing && selectedFilm?.candidateCount == null) editing = false
    }
    Surface(color=colors.background, modifier=Modifier.fillMaxSize()) {
        Column(Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.safeDrawing)) {
            Row(Modifier.fillMaxWidth().heightIn(min=58.dp).padding(horizontal=12.dp),
                verticalAlignment=Alignment.CenterVertically) {
                BoxWithConstraints(Modifier.weight(1f).padding(start=8.dp)) {
                    val titleWidth = 116.dp * LocalDensity.current.fontScale
                    val showTitle = maxWidth >= titleWidth
                    val showMark = !showTitle || maxWidth >= titleWidth + 38.dp
                    Row(horizontalArrangement=Arrangement.spacedBy(10.dp), verticalAlignment=Alignment.CenterVertically) {
                        if (showMark) Icon(painterResource(R.drawable.highlightcraft_mark),
                            contentDescription=if (showTitle) null else "HighlightCraft", modifier=Modifier.size(28.dp))
                        if (showTitle) Text("HighlightCraft", fontSize=18.sp, fontWeight=FontWeight.SemiBold,
                            letterSpacing=(-0.7).sp, maxLines=1)
                    }
                }
                TextButton(
                    onClick = { if (settings) closeSettings() else settings = true },
                    modifier = Modifier.heightIn(min = 48.dp),
                    colors = ButtonDefaults.textButtonColors(contentColor = colors.onSurface),
                ) {
                    Glyph(if (settings) Mark.Folder else Mark.Settings, size=19.dp)
                    Spacer(Modifier.width(8.dp))
                    Text(if (settings) "影片庫" else "設定")
                }
            }
            HorizontalDivider(color=colors.outlineVariant)
            val openLibrary: (Boolean) -> Unit = { showHighlights ->
                highlights = showHighlights
                selected = null
                previewKey = null
                if (driveEditor) act.offerLink(null)
                driveEditor = false
            }
            if (!settings) BoxWithConstraints(Modifier.fillMaxWidth()) {
                if (currentMatch == null || maxWidth >= 620.dp) {
                    PrimaryTabRow(selectedTabIndex = if (highlights) 1 else 0) {
                        Tab(selected = !highlights, onClick = { openLibrary(false) }, text = { Text("影片庫") },
                            unselectedContentColor = colors.onSurfaceVariant)
                        Tab(selected = highlights, onClick = { openLibrary(true) }, text = { Text("比賽精華") },
                            unselectedContentColor = colors.onSurfaceVariant)
                    }
                }
            }
            BoxWithConstraints(Modifier.fillMaxSize()) {
                val availableWidth = maxWidth
                val availableHeight = maxHeight
                var origin by remember { mutableStateOf(Offset.Zero) }
                val density = LocalDensity.current
                val hingeStart = with(density) { ((hinge?.startPx ?: 0) - (if (hinge?.vertical == true) origin.x else origin.y)).toDp() }
                val seam = with(density) { ((hinge?.endPx ?: 0) - (hinge?.startPx ?: 0)).coerceAtLeast(0).toDp() }
                val reviewDensity = Density(density.density, density.fontScale * listOf(1f, 1.1f, 1.2f)[reviewText])
                val minimumPane = if ((if (currentMatch != null) reviewDensity else density).fontScale >= 1.65f) 310.dp else 268.dp
                val verticalFold = hinge?.vertical == true && hingeStart >= minimumPane && availableWidth-hingeStart-seam >= minimumPane
                val tabletop = hinge?.vertical == false && hingeStart >= 136.dp && availableHeight-hingeStart-seam >= 160.dp
                val dual = verticalFold || (availableWidth >= 620.dp && availableWidth >= minimumPane*2 && !tabletop)
                val leftWidth = if (verticalFold) hingeStart else (availableWidth * 0.47f).coerceIn(minimumPane, 480.dp)
                val reviewWidth = if (verticalFold || !dual) leftWidth else
                    (availableWidth * listOf(0.48f, 0.56f, 0.64f)[playerWidth]).coerceIn(minimumPane, availableWidth - minimumPane)
                val clearSelection = { selected = null; previewKey = null }
                BackHandler(settings || driveEditor || selectedFilm != null && (highlights || !dual && !tabletop)) {
                    when {
                        settings -> closeSettings()
                        driveEditor -> { driveEditor = false; act.offerLink(null) }
                        hasReviewPlayback -> previewKey = null
                        else -> clearSelection()
                    }
                }
                Box(Modifier.fillMaxSize().onGloballyPositioned { origin = it.positionInWindow() }) {
                    val pickRow: (String) -> Unit = { key ->
                        selected = key
                        driveEditor = false
                        val picked = state.films.firstOrNull { it.key == key }
                        editing = highlights && picked?.candidateCount != null && picked.highlights.isEmpty()
                    }
                    val openSettings = {
                        if (state.phoneLinked && state.session == null) act.phoneLogin()
                        else {
                            returnAfterLogin = state.session == null
                            settings = true
                            if (state.session == null && state.phoneCode == null && state.cloudChallenge == null) act.phoneLogin()
                        }
                    }
                    val pickDrive = { driveEditor = true; act.offerLink("") }
                    val library: @Composable (Boolean) -> Unit = { companion ->
                        if (highlights) HighlightLibrary(state, highlightListState, selected, pickRow,
                            openSettings, { openLibrary(false) }, act.refresh, act.earlierJobs)
                        else FilmLibrary(state, act, listState, selected, pickRow, pickDrive, openSettings, companion, filter) { filter = it }
                    }
                    val detail: @Composable (Boolean) -> Unit = { back ->
                        when {
                            driveEditor -> DrivePane(state, act, openSettings) { driveEditor = false; act.offerLink(null) }
                            highlights -> Box(Modifier.fillMaxSize().padding(24.dp), contentAlignment = Alignment.Center) {
                                Subtext("從比賽清單選一場，查看精華和單球片段。")
                            }
                            selectedFilm != null -> FilmDetail(selectedFilm, state, act, openSettings,
                                { previewName = null; previewKey = selectedFilm.key }, if (back) ({ selected = null }) else null,
                                openHighlights = { highlights = true }, openCandidates = openEditor)
                            else -> DestinationPane(state, openSettings, act.workspace)
                        }
                    }
                    if (settings) SettingsPane(state, act, openUpdate, officialUpdateLogin = updateLogin)
                    else if (currentMatch != null) {
                        val matchDetail: @Composable () -> Unit = {
                            HighlightReview(currentMatch, state, act, clearSelection,
                                showTechnical = technical, setTechnical = { technical = it }, openCandidates = openEditor,
                                openLayout = { reviewLayoutOpen = true },
                                reelPlaybackAction = !dual && !tabletop || hasReviewPlayback && video?.kind != HighlightKind.Reel,
                                play = { clip -> previewName = clip.filename; previewKey = currentMatch.key },
                                chosen = chosen, choose = { chosen = it }, export = exportAction,
                                spacing = playerSpacing, playing = video.takeIf { hasReviewPlayback },
                                pointCardsFirst = !dual && !tabletop && hasReviewPlayback && video?.kind == HighlightKind.Point)
                        }
                        CompositionLocalProvider(LocalDensity provides reviewDensity) {
                            when {
                                tabletop -> Column(Modifier.fillMaxSize()) {
                                    Box(Modifier.fillMaxWidth().height(hingeStart)) { reviewPlayer(true) }
                                    Spacer(Modifier.height(seam))
                                    HorizontalDivider(color = colors.outlineVariant)
                                    Box(Modifier.weight(1f)) { matchDetail() }
                                }
                                dual -> Row(Modifier.fillMaxSize()) {
                                    Box(Modifier.width(reviewWidth).fillMaxHeight()) { reviewPlayer(verticalFold) }
                                    if (verticalFold) Spacer(Modifier.width(seam))
                                    VerticalDivider(color = colors.outlineVariant)
                                    Surface(Modifier.weight(1f).fillMaxHeight(), color = colors.surfaceContainerLow) {
                                        matchDetail()
                                    }
                                }
                                else -> Column(Modifier.fillMaxSize()) {
                                    if (hasReviewPlayback) {
                                        val comparing = video?.originalRallyWindow() != null
                                        val playerShare = if (comparing) 0.54f else 0.46f
                                        val frameWidth = (availableWidth - playerSpacing * 2).coerceAtLeast(0.dp) *
                                            listOf(0.8f, 0.9f, 1f)[playerWidth]
                                        val controls = if (comparing) 108.dp else 54.dp
                                        val playerHeight = frameWidth * (9f / 16f) + playerSpacing * 2 + controls
                                        Box(Modifier.height(playerHeight.coerceAtMost(availableHeight * playerShare)).fillMaxWidth()) {
                                            reviewPlayer(true)
                                        }
                                        HorizontalDivider(color = colors.outlineVariant)
                                    }
                                    Box(Modifier.weight(1f)) { matchDetail() }
                                }
                            }
                        }
                    } else if (tabletop) {
                        Column(Modifier.fillMaxSize()) {
                            Box(Modifier.fillMaxWidth().height(hingeStart)) { detail(false) }
                            Spacer(Modifier.height(seam))
                            HorizontalDivider(color=colors.outlineVariant)
                            library(true)
                        }
                    } else if (dual) {
                        Row(Modifier.fillMaxSize()) {
                            Box(Modifier.width(leftWidth).fillMaxHeight()) {
                                library(true)
                            }
                            Spacer(Modifier.width(seam))
                            VerticalDivider(color=colors.outlineVariant)
                            Surface(Modifier.weight(1f).fillMaxHeight(), color=colors.surfaceContainerLowest) { detail(false) }
                        }
                    } else if (selectedFilm != null || driveEditor) detail(true)
                    else library(false)
                    SnackbarHost(snackbar, Modifier.align(Alignment.BottomCenter).padding(12.dp))
                }
            }
        }
    }
    if (playing != null && validPlayback && !hasReviewPlayback && !settings) {
        Playback(playing, video, act.preview) { previewKey = null }
    }
    UpdatePrompt(updater, updateOpen, state.workspaceSession,
        onReauthenticate = { rejected ->
            updateOpen = false
            updateLogin = true
            returnAfterLogin = true
            settings = true
            if (rejected != null && state.workspaceSession?.sameLogin(rejected) == true) act.expireSession()
        },
        onResumeUpdate = { updateLogin = false; updateOpen = true },
    ) { updateOpen = false }
    if (reviewLayoutOpen && currentMatch != null) ReviewLayoutDialog(
        playerWidth, reviewSpacing, reviewText,
        setWidth = { playerWidth = it; layoutPrefs.edit { putInt("playerWidth", it) } },
        setSpacing = { reviewSpacing = it; layoutPrefs.edit { putInt("spacing", it) } },
        setText = { reviewText = it; layoutPrefs.edit { putInt("text", it) } },
        close = { reviewLayoutOpen = false },
    )
}

@Composable private fun FilmLibrary(state: StudioState, act: StudioActions,
    list: androidx.compose.foundation.lazy.LazyListState, selected: String?,
    select: (String) -> Unit, openDrive: () -> Unit, settings: () -> Unit, companion: Boolean,
    filter: FilmStage?, onFilter: (FilmStage?) -> Unit,
) {
    val c = MaterialTheme.colorScheme
    var chooseOriginals by rememberSaveable { mutableStateOf(false) }
    val sendsToWorkspace = state.workspaceSession != null
    val originals = state.films.filter {
        if (sendsToWorkspace) it.source == Source.Draft else it.driveOriginal != null
    }
    val batchLabel = if (sendsToWorkspace) {
        if (state.driveArchiveEnabled == true) "歸檔並剪輯" else "送剪輯"
    } else "交給 Drive App"
    if (chooseOriginals) OriginalSelection(originals, batchLabel, { chooseOriginals = false }) { ids ->
        chooseOriginals = false
        if (sendsToWorkspace) act.submitBatch(ids.map { it.removePrefix("draft/") }) else act.saveToDrive(ids)
    }
    LazyColumn(state=list, modifier=Modifier.fillMaxSize().semantics { contentDescription = "影片清單" }, contentPadding=PaddingValues(start=20.dp,end=20.dp,top=22.dp,bottom=32.dp),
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
                colors=ButtonDefaults.buttonColors(containerColor=c.primaryContainer, contentColor=c.onPrimaryContainer),
                modifier=Modifier.fillMaxWidth().heightIn(min=52.dp)) {
                Glyph(Mark.Folder, size=20.dp); Spacer(Modifier.width(10.dp)); Text("選取手機影片")
            }
            if (originals.size > 1) TextButton(onClick = { chooseOriginals = true },
                enabled = state.pendingSubmit == null && !state.connecting,
                modifier = Modifier.heightIn(min = 48.dp)) { Text("選取多支影片") }
            if (sendsToWorkspace) TextButton(onClick=openDrive, modifier=Modifier.heightIn(min=48.dp)) {
                Glyph(Mark.Cloud, size=19.dp); Spacer(Modifier.width(8.dp)); Text("匯入 Google Drive 連結")
            }
        }
        if (!companion && state.session == null) item {
            Surface(shape=RoundedCornerShape(8.dp), color=c.surfaceContainer, onClick=settings) {
                Row(Modifier.fillMaxWidth().padding(16.dp), verticalAlignment=Alignment.CenterVertically) {
                    Glyph(Mark.Fingerprint, size=26.dp)
                    Spacer(Modifier.width(12.dp))
                    Column(Modifier.weight(1f)) {
                        SectionTitle(if (state.phoneLinked) "指紋登入" else "連結這支手機")
                        Subtext(if (state.phoneLinked) "開啟你的比賽精華" else "首次確認後就能用指紋登入")
                    }
                    Glyph(Mark.Chevron,size=16.dp)
                }
            }
        }
        if (state.workspaceSession?.isOfficialUpdateWorkspace == true && !state.phoneLinked) item {
            OutlinedButton(onClick = act.phoneLogin, enabled = state.initialized && !state.connecting,
                modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp)) {
                Glyph(Mark.Fingerprint)
                Spacer(Modifier.width(8.dp))
                Text(if (state.connecting) "驗證中…" else "啟用指紋登入")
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
        if (state.films.isNotEmpty()) {
            item(key = "filters") {
                LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    items(listOf(null) + FilmStage.entries) { stage ->
                        FilterChip(
                            selected = filter == stage,
                            onClick = { onFilter(stage) },
                            label = { Text(stage?.label ?: "全部") },
                            modifier = Modifier.heightIn(min = 48.dp),
                            colors = FilterChipDefaults.filterChipColors(
                                selectedContainerColor = c.secondaryContainer,
                                selectedLabelColor = c.onSecondaryContainer,
                            ),
                        )
                    }
                }
            }
        }
        val visible = state.films.filter { filter == null || it.stage == filter }
        if (filter != null && visible.isEmpty() && state.films.isNotEmpty()) item {
            Subtext("目前沒有「${filter.label}」的影片。")
        }
        for (stage in FilmStage.entries) {
            val heading = stage.label
            val group = visible.filter { it.stage == stage }
            if (group.isNotEmpty()) {
                if (filter == null) item(key = "group-$heading") {
                    SectionTitle(heading)
                }
                items(group, key={ it.key }) { film ->
                    Surface(onClick={ select(film.key) }, shape=RoundedCornerShape(8.dp),
                        color=if (selected == film.key) c.secondaryContainer else c.surfaceContainerLowest) {
                        Column(Modifier.fillMaxWidth().padding(horizontal=14.dp, vertical=12.dp)) {
                            Row(verticalAlignment=Alignment.CenterVertically, horizontalArrangement=Arrangement.spacedBy(12.dp)) {
                                Column(Modifier.weight(1f)) {
                                    Text(film.libraryTitle, maxLines = 2, overflow = TextOverflow.Ellipsis,
                                        style = MaterialTheme.typography.titleMedium.copy(fontFeatureSettings = "tnum"))
                                    Text("${film.status} · ${film.caption}", style=MaterialTheme.typography.bodySmall,
                                        color=if (film.error) c.error else c.onSurfaceVariant)
                                    film.archive?.let { archive ->
                                        Text("Drive 原片 · ${archive.status.label}", style = MaterialTheme.typography.bodySmall,
                                            color = if (archive.status == CraftArchiveStatus.Failed) c.error else c.onSurfaceVariant)
                                    }
                                }
                                if (film.playable || film.file != null ||
                                    (film.source == Source.Transfer && film.stage != FilmStage.Finished)) {
                                    key(state.session, film.key, film.playbackRevision) {
                                        val thumbnail by produceState<Bitmap?>(null) {
                                            value = act.thumbnail(film)
                                        }
                                        FrameImage(thumbnail, Modifier.width(80.dp).aspectRatio(16f / 9f)
                                            .testTag("film-thumbnail"))
                                    }
                                } else {
                                    Glyph(Mark.Chevron, size = 14.dp, ink = c.onSurfaceVariant)
                                }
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
        color=MaterialTheme.colorScheme.secondary, trackColor=MaterialTheme.colorScheme.outlineVariant,
        gapSize=0.dp, drawStopIndicator={})
}
