package me.momonong.highlightcraft

import android.media.MediaPlayer
import android.widget.MediaController
import android.widget.VideoView
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.autofill.ContentType
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.*
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import java.io.File
import kotlin.math.roundToInt
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay

@Composable internal fun OriginalSelection(films: List<Film>, submitLabel: String, close: () -> Unit, save: (List<String>) -> Unit) {
    var selected by rememberSaveable { mutableStateOf<List<String>>(emptyList()) }
    val visible = films.filter { it.key in selected }.map { it.key }
    AlertDialog(onDismissRequest=close, title={ Text("選擇要上傳的影片") }, text={
        LazyColumn(Modifier.heightIn(max=360.dp)) {
            items(films, key={ it.key }) { film ->
                val checked = film.key in selected
                Row(Modifier.fillMaxWidth().heightIn(min=48.dp).toggleable(checked, role=Role.Checkbox) {
                    selected = if (it) selected + film.key else selected - film.key
                }, verticalAlignment=Alignment.CenterVertically) {
                    Checkbox(checked=checked, onCheckedChange=null)
                    Spacer(Modifier.width(8.dp))
                    Text(film.title)
                }
            }
        }
    }, confirmButton={
        Button(enabled=visible.isNotEmpty(), onClick={ save(visible) }) { Text("$submitLabel（${visible.size}）") }
    }, dismissButton={ TextButton(onClick=close) { Text("取消") } })
}

@Composable private fun Pane(modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) {
    Column(modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal=22.dp,vertical=20.dp),
        verticalArrangement=Arrangement.spacedBy(14.dp), content=content)
}

@Composable private fun BackLink(action: () -> Unit) {
    TextButton(onClick=action, contentPadding=PaddingValues(end=10.dp), modifier=Modifier.heightIn(min=48.dp)) {
        Glyph(Mark.Back,size=18.dp); Spacer(Modifier.width(7.dp)); Text("返回影片庫")
    }
}

@Composable internal fun DestinationPane(state: StudioState, settings: () -> Unit, workspace: () -> Unit) {
    Pane {
        SectionTitle("上傳目的地")
        if (state.session == null) {
            Text("HighlightCraft", style=MaterialTheme.typography.headlineSmall, fontWeight=FontWeight.Medium)
            Subtext("連結後就能傳送原片、查看進度與播放精華。")
            OutlinedButton(onClick=settings, modifier=Modifier.heightIn(min=48.dp)) { Text(if (state.phoneLinked) "指紋登入" else "連結這支手機") }
        } else {
            Text(state.session.displayName, style=MaterialTheme.typography.headlineSmall, fontWeight=FontWeight.Medium)
            if (state.session.cloud != null) Subtext(CLOUD_FOLDER_LABEL)
            HorizontalDivider(color=MaterialTheme.colorScheme.outlineVariant)
            Subtext(when {
                state.session.cloud != null -> "原片可傳到已登入的 pCloud。"
                state.driveArchiveEnabled == true -> "工作區會接收原片，再分別執行 Google Drive 歸檔和剪輯。"
                else -> "選擇影片可查看上傳與剪輯進度。"
            })
            TextButton(onClick=workspace) { Text(if (state.session.cloud != null) "開啟 pCloud" else "在瀏覽器開啟工作區") }
        }
    }
}

@Composable internal fun FilmDetail(film: Film, state: StudioState, act: StudioActions,
    settings: () -> Unit, preview: () -> Unit, back: (() -> Unit)?, openHighlights: () -> Unit, openCandidates: () -> Unit = {}) {
    var remove by rememberSaveable(film.key) { mutableStateOf(false) }
    val c = MaterialTheme.colorScheme
    key(film.key) { Pane {
        if (back != null) BackLink(back)
        SectionTitle(when (film.source) {
            Source.Draft -> "上傳前確認"; Source.Transfer -> "上傳進度"; Source.Job -> "剪輯詳情"; Source.Drive -> "Drive 匯入"; Source.Cloud -> "雲端原片"
        })
        if (film.file != null) {
            Box(Modifier.fillMaxWidth().aspectRatio(16f/9f), contentAlignment=Alignment.BottomEnd) {
                FilmFrame(film.file,Modifier.fillMaxSize())
                FilledTonalButton(onClick=preview,modifier=Modifier.padding(8.dp).heightIn(min=48.dp)) {
                    Glyph(Mark.Play,size=14.dp); Spacer(Modifier.width(6.dp)); Text("預覽原片")
                }
            }
        }
        val displayTitle = film.libraryTitle
        Text(displayTitle, Modifier.semantics { heading() }, fontSize=22.sp, lineHeight=29.sp,
            fontWeight=FontWeight.SemiBold)
        if (film.source != Source.Job && displayTitle != film.title) Subtext(film.title)
        HorizontalDivider(color=c.outlineVariant)
        Row(Modifier.fillMaxWidth(), verticalAlignment=Alignment.CenterVertically) {
            Text(film.status,Modifier.weight(1f),color=if (film.error) c.error else c.onSurface,
                fontWeight=FontWeight.Medium)
            film.fraction?.let {
                val percent = (it * 100).roundToInt()
                val shown = if (film.action == Action.Pause) minOf(percent, 99) else percent
                Text("$shown%", color=c.secondary,
                    style=MaterialTheme.typography.titleLarge.copy(fontFeatureSettings="tnum"))
            }
        }
        film.fraction?.let { Meter(it) }
        Subtext(film.caption)
        Subtext(film.context)
        if (film.source == Source.Draft) {
            Subtext(when {
                state.session?.cloud != null -> "原片將傳至已登入的 pCloud。"
                state.driveArchiveEnabled == true -> "原片會另行歸檔到 Google Drive。分析完成後即可挑球。"
                state.workspaceSession != null -> "原片將送到 ${state.workspaceSession?.displayName} 的剪輯工作區。"
                else -> "連結手機後就能送出原片，並在這裡查看剪輯進度。"
            })
        }
        if (film.candidateCount != null && act.cuts != null) {
            Button(onClick = openCandidates, modifier = Modifier.fillMaxWidth().heightIn(min = 50.dp)) {
                Text(if (film.candidateCount == 0) "手動補球" else "挑球與調整剪點 · ${film.candidateCount} 段")
            }
        }
        if (film.playable && film.source == Source.Job) {
            Button(onClick=preview,modifier=Modifier.fillMaxWidth().heightIn(min=50.dp)) {
                Glyph(Mark.Play,size=16.dp); Spacer(Modifier.width(8.dp)); Text("播放剪輯")
            }
            if (film.highlights.isNotEmpty()) OutlinedButton(onClick = openHighlights,
                modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp)) { Text("挑球與分享") }
        }
        val label = when (film.action) {
            Action.Upload -> when {
                state.session == null -> if (state.phoneLinked) "指紋登入" else "連結手機後送剪輯"
                state.session.cloud != null -> "傳至 pCloud"
                state.driveArchiveEnabled == true -> "歸檔原片並送剪輯"
                else -> "送至剪輯主機"
            }
            Action.Pause -> "暫停上傳"
            Action.Resume -> "繼續上傳"
            Action.Workspace -> if (state.session?.cloud != null) "在 pCloud 查看" else "開啟網頁工作區"
            else -> null
        }
        if (label != null && film.candidateCount == null && !(film.playable && film.source == Source.Job)) {
            val perform = {
                when (film.action) {
                    Action.Upload -> if (state.session == null) settings() else act.submit(film.id)
                    Action.Pause -> act.transfer(film.id, true)
                    Action.Resume -> act.transfer(film.id, false)
                    Action.Workspace -> act.workspace()
                    else -> Unit
                }
            }
            Button(onClick=perform, enabled=state.pendingSubmit == null && !state.connecting,
                modifier=Modifier.fillMaxWidth().heightIn(min=50.dp)) { Text(label) }
        }
        if (film.source == Source.Job && state.workspaceSession != null) {
            HorizontalDivider(color = c.outlineVariant)
            ArchiveDetail(film, state, act)
        }
        if (film.driveOriginal != null && state.canManuallySaveToDrive) {
            OutlinedButton(onClick = { act.saveToDrive(listOf(film.key)) },
                modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp)) { Text("在 Drive App 手動儲存") }
        }
        if (film.source == Source.Draft) TextButton(onClick={ remove = true }, enabled=state.pendingSubmit == null) {
            Text("移出待上傳清單")
        }
        if (film.canDiscard) TextButton(onClick={ remove = true }) { Text("清除手機暫存") }
    } }
    if (remove) AlertDialog(onDismissRequest={ remove=false }, title={Text("移出這支影片？")},
        text={Text(if (film.canDiscard) "移除這筆手機傳送紀錄與暫存副本。相簿原片和主機已收到的內容會保留。"
            else "只會移除 HighlightCraft 裡的待上傳副本。相簿原片會保留。")},
        confirmButton={TextButton(onClick={ remove=false; if (film.canDiscard) act.discard(film.id) else act.remove(film.id) }) { Text("移出") }},
        dismissButton={TextButton(onClick={ remove=false }) { Text("取消") }})
}

@Composable internal fun SettingsPane(
    state: StudioState,
    act: StudioActions,
    openUpdate: () -> Unit,
    officialUpdateLogin: Boolean = false,
) {
    var address by rememberSaveable(state.address, officialUpdateLogin) {
        mutableStateOf(if (officialUpdateLogin) CraftApi.DEFAULT_BASE else state.address)
    }
    var useWorkspace by rememberSaveable(officialUpdateLogin) {
        mutableStateOf(officialUpdateLogin || state.cloudChallenge == null)
    }
    var manual by rememberSaveable(officialUpdateLogin, state.session) { mutableStateOf(false) }
    var custom by rememberSaveable(officialUpdateLogin) { mutableStateOf(false) }
    var username by rememberSaveable(useWorkspace) { mutableStateOf("") }
    var password by remember(useWorkspace) { mutableStateOf("") }
    var signingOut by rememberSaveable { mutableStateOf(false) }
    val session = state.session
    val colors = MaterialTheme.colorScheme
    val fieldShape = RoundedCornerShape(10.dp)
    val accountTitle = if (session?.cloud != null || session == null && !useWorkspace) "pCloud 帳號" else "登入與安全"
    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
        Column(
            Modifier.widthIn(max = 592.dp).fillMaxSize().verticalScroll(rememberScrollState())
                .padding(start = 16.dp, end = 16.dp, top = 16.dp, bottom = 32.dp),
            verticalArrangement = Arrangement.spacedBy(20.dp),
        ) {
            Text("設定", Modifier.semantics { heading() }, style = MaterialTheme.typography.headlineSmall,
                fontWeight = FontWeight.SemiBold)
            if (!officialUpdateLogin) SettingsUpdateRow(openUpdate)

            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                SectionTitle(accountTitle)
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    color = colors.surfaceContainerLowest,
                    contentColor = colors.onSurface,
                    shape = RoundedCornerShape(16.dp),
                ) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        if (session == null && !manual && useWorkspace) {
                            PhoneAccess(state, act)
                            if (state.phoneCode == null) {
                                TextButton(onClick = { manual = true }, enabled = !state.connecting,
                                    modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp)) {
                                    Text("其他登入方式")
                                }
                            }
                            state.error?.let { Text(it, color = colors.error) }
                        } else if (session == null) {
                            if (!useWorkspace) Subtext("原片會存到 $CLOUD_FOLDER_LABEL。")
                            if (state.cloudChallenge != null && !useWorkspace) {
                                CloudVerification(state.cloudChallenge, state.connecting, act)
                            } else {
                                if (useWorkspace && !officialUpdateLogin) {
                                    TextButton(onClick = { custom = !custom }, enabled = !state.connecting) {
                                        Text(if (custom) "使用預設主機" else "使用其他主機")
                                    }
                                }
                                if (useWorkspace && custom && !officialUpdateLogin) OutlinedTextField(
                                    value = address, onValueChange = { address = it }, label = { Text("伺服器網址") },
                                    modifier = Modifier.fillMaxWidth(), singleLine = true, shape = fieldShape,
                                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
                                    enabled = !state.connecting, readOnly = officialUpdateLogin,
                                )
                                OutlinedTextField(
                                    value = username, onValueChange = { username = it },
                                    label = { Text(if (useWorkspace) "帳號" else "電子郵件") },
                                    modifier = Modifier.fillMaxWidth().semantics { contentType = ContentType.Username },
                                    singleLine = true, enabled = !state.connecting, shape = fieldShape,
                                    keyboardOptions = KeyboardOptions(keyboardType = if (useWorkspace) KeyboardType.Text else KeyboardType.Email),
                                )
                                OutlinedTextField(
                                    value = password, onValueChange = { password = it }, label = { Text("密碼") },
                                    modifier = Modifier.fillMaxWidth().semantics { contentType = ContentType.Password },
                                    singleLine = true, enabled = !state.connecting, shape = fieldShape,
                                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password),
                                    visualTransformation = PasswordVisualTransformation(),
                                )
                                Button(
                                    onClick = {
                                        val value = password
                                        password = ""
                                        if (useWorkspace) act.connect(if (custom && !officialUpdateLogin) address else CraftApi.DEFAULT_BASE, username, value)
                                        else act.connectCloud(username, value.toCharArray())
                                    },
                                    enabled = state.initialized && !state.connecting && (!useWorkspace || !custom || address.isNotBlank()) &&
                                        username.isNotBlank() && password.isNotEmpty(),
                                    modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp),
                                ) { Text(if (state.connecting) "正在登入…" else if (useWorkspace) "使用帳號登入" else "登入 pCloud") }
                                if (!officialUpdateLogin) TextButton(
                                    onClick = { useWorkspace = !useWorkspace }, enabled = !state.connecting,
                                    modifier = Modifier.align(Alignment.CenterHorizontally).heightIn(min = 48.dp),
                                ) { Text(if (useWorkspace) "改用 pCloud" else "改用帳號登入") }
                                TextButton(
                                    onClick = { useWorkspace = true; manual = false },
                                    enabled = !state.connecting,
                                    modifier = Modifier.align(Alignment.CenterHorizontally).heightIn(min = 48.dp),
                                ) { Text("返回指紋登入") }
                            }
                            state.error?.let { Text(it, color = colors.error) }
                        } else {
                            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                Text("已登入", style = MaterialTheme.typography.labelMedium, color = colors.onSurfaceVariant)
                                Text(session.displayName, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.SemiBold)
                                if (session.cloud != null) Subtext(CLOUD_FOLDER_LABEL)
                                else if (!session.isOfficialUpdateWorkspace) Subtext(session.base)
                            }
                            if (session.isOfficialUpdateWorkspace) {
                                if (state.phoneLinked) {
                                    Row(verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                                        Glyph(Mark.Fingerprint, ink = colors.tertiary)
                                        Text("指紋登入已啟用", style = MaterialTheme.typography.titleMedium)
                                    }
                                    Subtext("登入到期時，用指紋就能繼續。登出會解除本機綁定。")
                                } else {
                                    PhoneAccess(state, act)
                                    state.error?.let { Text(it, color = colors.error) }
                                }
                            }
                            HorizontalDivider(color = colors.outlineVariant)
                            TextButton(
                                onClick = { signingOut = true },
                                enabled = !state.connecting && state.receiving == null && state.pendingSubmit == null &&
                                    !state.importing && state.retryingArchive == null,
                                modifier = Modifier.heightIn(min = 48.dp),
                                colors = ButtonDefaults.textButtonColors(contentColor = colors.error),
                            ) { Text("登出") }
                        }
                    }
                }
            }
            if (officialUpdateLogin) SettingsUpdateRow(openUpdate)
        }
    }
    if (signingOut) AlertDialog(onDismissRequest={signingOut=false}, title={ Text("登出這個帳號？") },
        text={Text(if (state.phoneLinked && session?.isOfficialUpdateWorkspace == true)
            "登出會解除這支手機的指紋登入，並暫停影片傳送。"
            else "傳送中的影片會暫停，下次用同一個帳號登入即可繼續。")},
        confirmButton={ TextButton(onClick={signingOut=false;act.disconnect()}){Text("登出")} },
        dismissButton={ TextButton(onClick={signingOut=false}){Text("取消")} })
}

@Composable private fun PhoneAccess(state: StudioState, act: StudioActions) {
    val code = state.phoneCode
    val action = when {
        code != null -> "已確認，用指紋登入"
        state.phoneLinked -> "指紋登入"
        state.session != null -> "啟用指紋登入"
        else -> "連結這支手機"
    }
    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
        if (code == null) {
            Subtext(when {
                state.phoneLinked -> "用手機的指紋開啟你的影片庫。"
                state.session != null -> "使用目前帳號。下次登入時，只要確認指紋。"
                else -> "首次連結需要確認帳號。完成後，就能用指紋登入。"
            })
        } else {
            Text("核對手機代碼", style = MaterialTheme.typography.titleMedium)
            Text(code, style = MaterialTheme.typography.headlineMedium, letterSpacing = 4.sp,
                fontWeight = FontWeight.SemiBold)
            Subtext("請在 5 分鐘內開啟網頁，確認代碼相符並允許登入，再回到這裡。")
            OutlinedButton(onClick = act.openPhoneApproval, enabled = !state.connecting,
                modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp)) { Text("開啟授權頁面") }
        }
        Button(onClick = act.phoneLogin, enabled = state.initialized && !state.connecting,
            modifier = Modifier.fillMaxWidth().heightIn(min = 52.dp)) {
            Glyph(Mark.Fingerprint)
            Spacer(Modifier.width(10.dp))
            Text(if (state.connecting) "驗證中…" else action)
        }
        if (code != null) TextButton(onClick = act.cancelPhoneLink, enabled = !state.connecting,
            modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp)) { Text("取消連結") }
    }
}

@Composable private fun SettingsUpdateRow(open: () -> Unit) {
    val colors = MaterialTheme.colorScheme
    Surface(
        onClick = open,
        modifier = Modifier.fillMaxWidth().semantics { role = Role.Button },
        shape = RoundedCornerShape(16.dp),
        color = colors.secondaryContainer,
        contentColor = colors.onSecondaryContainer,
    ) {
        Row(
            Modifier.heightIn(min = 72.dp).padding(horizontal = 16.dp, vertical = 12.dp),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Glyph(Mark.Refresh, size = 20.dp)
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text("應用程式更新", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                Text("版本 ${BuildConfig.VERSION_NAME}",
                    style = MaterialTheme.typography.bodySmall)
            }
            Glyph(Mark.Chevron, size = 16.dp)
        }
    }
}

@Composable private fun CloudVerification(challenge: PCloudChallenge, busy: Boolean, act: StudioActions) {
    var recovery by remember(challenge) { mutableStateOf(false) }
    var code by remember(challenge, recovery) { mutableStateOf("") }
    val hint = when {
        recovery -> "輸入你保存的 pCloud 備用碼。"
        challenge.type == PCloudTwoFactor.AUTHENTICATOR -> "輸入驗證器產生的 pCloud 驗證碼。"
        else -> "輸入 pCloud 提供的雙重驗證碼。"
    }
    Subtext(hint)
    OutlinedTextField(value=code,onValueChange={code=it},label={Text(if (recovery) "備用碼" else "驗證碼")},
        modifier=Modifier.fillMaxWidth(), singleLine=true, enabled=!busy,
        keyboardOptions=KeyboardOptions(keyboardType=if (recovery) KeyboardType.Ascii else KeyboardType.Number))
    Button(onClick={val value=code.toCharArray(); code=""; act.verifyCloudCode(value,recovery)},
        enabled=!busy && code.isNotBlank(), modifier=Modifier.fillMaxWidth().heightIn(min=50.dp)) { Text("驗證並登入") }
    if (challenge.type == PCloudTwoFactor.SMS && !recovery) TextButton(onClick={act.requestCloudCode(PCloudCodeDelivery.SMS)},enabled=!busy) { Text("傳送簡訊驗證碼") }
    if (challenge.hasDevices && !recovery) TextButton(onClick={act.requestCloudCode(PCloudCodeDelivery.DEVICE)},enabled=!busy) { Text("傳送到已登入的裝置") }
    TextButton(onClick={recovery=!recovery},enabled=!busy) { Text(if (recovery) "改用驗證碼" else "使用備用碼") }
    TextButton(onClick=act.cancelCloudLogin,enabled=!busy) { Text("返回帳號登入") }
}

@Composable internal fun DrivePane(state: StudioState, act: StudioActions, settings: () -> Unit, close: () -> Unit) {
    var value by rememberSaveable(state.incomingLink) { mutableStateOf(state.incomingLink.orEmpty()) }
    val valid = sharedDriveUrl(value) == value.trim() && value.isNotBlank()
    Pane {
        BackLink(close)
        Text("匯入 Drive 影片",Modifier.semantics { heading() },style=MaterialTheme.typography.headlineSmall,fontWeight=FontWeight.SemiBold)
        Subtext("貼上 Google Drive 的單一影片連結。主機需要能透過連結讀取這支影片。")
        OutlinedTextField(value=value,onValueChange={value=it},minLines=2,
            label={ Text("影片分享連結") },modifier=Modifier.fillMaxWidth(),
            keyboardOptions=KeyboardOptions(keyboardType=KeyboardType.Uri),enabled=!state.importing,
            isError=value.isNotBlank() && !valid)
        if (value.isNotBlank() && !valid) Text("請使用 drive.google.com 的單一檔案連結。",color=MaterialTheme.colorScheme.error)
        if (state.session?.cloud != null) Subtext("Drive 連結匯入需要剪輯主機。要存入 pCloud，請從相簿分享影片檔案。")
        Button(onClick={ if (state.session == null) {act.offerLink(value); settings()} else act.importLink(value) },
            enabled=valid && !state.importing && state.session?.cloud == null, modifier=Modifier.fillMaxWidth().heightIn(min=50.dp)) {
            Text(if (state.importing) "正在送出…" else if (state.session==null) "登入後匯入" else "開始匯入")
        }
        if (state.session != null) Subtext("匯入到 ${state.session.displayName} 的影片庫")
        state.error?.let { Text(it,color=MaterialTheme.colorScheme.error) }
    }
}

@Composable internal fun Playback(film: Film, video: HighlightVideo?,
    prepare: suspend (Film, HighlightVideo?, (Long, Long?) -> Unit) -> PlaybackMedia, close: () -> Unit) {
    Dialog(onDismissRequest = close, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Surface(modifier = Modifier.padding(12.dp).widthIn(max = 860.dp), shape = RoundedCornerShape(12.dp)) {
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Text(listOfNotNull(video?.label, film.title).joinToString(" · "), maxLines = 2,
                    overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.titleMedium)
                BoxWithConstraints(Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
                    Box(Modifier.heightIn(max = (maxHeight - 110.dp).coerceAtLeast(80.dp))) {
                        PlaybackSurface(film, video, prepare)
                    }
                }
                TextButton(onClick = close, modifier = Modifier.align(Alignment.End)) { Text("關閉播放器") }
            }
        }
    }
}

@Composable internal fun PlaybackSurface(
    film: Film, video: HighlightVideo?,
    prepare: suspend (Film, HighlightVideo?, (Long, Long?) -> Unit) -> PlaybackMedia,
    widthFraction: Float = 1f,
    window: ClipPlaybackWindow? = null,
) {
    val name = video?.filename
    val revision = film.playbackRevision
    var media by remember(film.key, name, revision) { mutableStateOf<PlaybackMedia?>(null) }
    var info by remember(film.key, name, revision) { mutableStateOf("正在開啟影片…") }
    var downloadFailed by remember(film.key, name, revision) { mutableStateOf(false) }
    var decodingError by remember(film.key, name, revision, window) { mutableStateOf<String?>(null) }
    val prepareCurrent by rememberUpdatedState(prepare)
    LaunchedEffect(film.key, name, revision) {
        try {
            media = prepareCurrent(film, video) { count, total ->
                info = "正在下載剪輯  ${byteLabel(count)}" + (total?.let { " / ${byteLabel(it)}" } ?: "")
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            info = e.message ?: "無法準備影片。"
            downloadFailed = true
        }
    }
    val current = media
    PlaybackFrame(widthFraction) {
        val error = decodingError
        if (current == null || downloadFailed || error != null) {
            Box(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.surfaceContainer).padding(12.dp),
                contentAlignment = Alignment.Center) {
                Text(error ?: info, color = if (downloadFailed || error != null) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite })
            }
        } else {
            key(current.file) {
                VideoFile(current.file, window) { decodingError = it }
            }
            if (current.fromCache) {
                Surface(Modifier.align(Alignment.TopEnd).padding(8.dp), shape = MaterialTheme.shapes.small,
                    color = MaterialTheme.colorScheme.surfaceContainerHigh) {
                    Text("本機快取", Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                        style = MaterialTheme.typography.labelSmall)
                }
            }
        }
    }
}

internal data class ClipPlaybackWindow(val startMs: Int, val endMs: Int, val durationMs: Int)

internal fun HighlightVideo.originalRallyWindow(): ClipPlaybackWindow? {
    val clipStart = start ?: return null
    val clipEnd = end ?: return null
    val coreStart = rallyStart ?: return null
    val coreEnd = rallyEnd ?: return null
    if (clipStart > coreStart || coreStart >= coreEnd || coreEnd > clipEnd) return null
    val startMs = ((coreStart - clipStart) * 1_000).roundToInt()
    val endMs = ((coreEnd - clipStart) * 1_000).roundToInt()
    val durationMs = ((clipEnd - clipStart) * 1_000).roundToInt()
    if (startMs >= endMs || (startMs == 0 && endMs == durationMs)) return null
    return ClipPlaybackWindow(startMs, endMs, durationMs)
}

@Composable
private fun VideoFile(file: File, window: ClipPlaybackWindow?, fail: (String) -> Unit) {
    var player by remember { mutableStateOf<VideoView?>(null) }
    var controller by remember { mutableStateOf<MediaController?>(null) }
    var prepared by remember { mutableStateOf<MediaPlayer?>(null) }
    var clipEnd by remember { mutableStateOf<Int?>(null) }
    var position by rememberSaveable { mutableIntStateOf(window?.startMs ?: 0) }
    var resumePlaying by rememberSaveable { mutableStateOf(true) }
    var readyToPlay by remember { mutableStateOf(false) }
    var appliedWindow by remember { mutableStateOf(window) }
    val onFailure by rememberUpdatedState(fail)
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    fun startIfReady() {
        if (readyToPlay && resumePlaying && lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
            player?.start()
        }
    }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_PAUSE) player?.let {
                val playing = it.isPlaying
                // Before preparation or a seek completes, isPlaying does not represent the user's intent.
                if (readyToPlay && it.duration >= 0) {
                    position = it.currentPosition.coerceAtLeast(0)
                    resumePlaying = playing
                }
                if (playing) it.pause()
            }
            if (event == Lifecycle.Event.ON_RESUME) startIfReady()
        }
        lifecycle.addObserver(observer)
        onDispose {
            lifecycle.removeObserver(observer)
            controller?.hide()
            player?.stopPlayback()
        }
    }
    LaunchedEffect(player, clipEnd) {
        val active = player ?: return@LaunchedEffect
        val end = clipEnd ?: return@LaunchedEffect
        while (true) {
            val playing = active.isPlaying
            if (playing && active.currentPosition >= end) active.pause()
            delay(if (playing) 16 else 80)
        }
    }
    LaunchedEffect(player, prepared, controller, window) {
        val view = player ?: return@LaunchedEffect
        val media = prepared ?: return@LaunchedEffect
        val controls = controller ?: return@LaunchedEffect
        readyToPlay = false
        val switchMode = window != appliedWindow
        appliedWindow = window
        val start = window?.startMs ?: 0
        val end = window?.endMs?.coerceAtMost(view.duration)
        if (end != null && start >= end) {
            onFailure("這支影片的長度與回合時間不符。")
            return@LaunchedEffect
        }
        clipEnd = end
        fun seek(milliseconds: Int) = media.seekTo(milliseconds.toLong(), MediaPlayer.SEEK_CLOSEST)
        if (end == null) controls.setMediaPlayer(view)
        else controls.setMediaPlayer(object : MediaController.MediaPlayerControl by view {
            override fun getDuration(): Int = end - start
            override fun getCurrentPosition(): Int = (view.currentPosition - start).coerceIn(0, duration)
            override fun seekTo(pos: Int) = seek((start + pos).coerceIn(start, end - 1))
            override fun start() {
                if (view.currentPosition >= end) seek(start)
                view.start()
            }
        })
        val target = if (switchMode || position < start || (end != null && position >= end)) start else position
        if (switchMode) resumePlaying = true
        position = target
        media.setOnSeekCompleteListener(null)
        if (view.currentPosition == target) {
            readyToPlay = true
            startIfReady()
        } else {
            if (view.isPlaying) view.pause()
            media.setOnSeekCompleteListener {
                media.setOnSeekCompleteListener(null)
                readyToPlay = true
                startIfReady()
            }
            seek(target)
        }
    }
    AndroidView(factory = { context ->
        val view = VideoView(context)
        val controls = MediaController(context)
        view.setMediaController(controls)
        controls.setAnchorView(view)
        view.setOnPreparedListener {
            readyToPlay = false
            prepared = it
        }
        view.setOnErrorListener { _, _, _ ->
            onFailure("此裝置無法解碼這支影片。可從工作區下載成品。")
            true
        }
        player = view
        controller = controls
        view.setVideoPath(file.absolutePath)
        view
    }, modifier = Modifier.fillMaxSize().background(Color.Black))
}

@Composable internal fun PlaybackFrame(widthFraction: Float, content: @Composable BoxScope.() -> Unit) {
    BoxWithConstraints(Modifier.fillMaxWidth(), contentAlignment = Alignment.TopCenter) {
        val aspectRatio = 16f / 9f
        val frameWidth = minOf(maxWidth * widthFraction, maxHeight * aspectRatio)
        Box(Modifier.width(frameWidth).aspectRatio(aspectRatio).clip(MaterialTheme.shapes.large)
            .semantics { contentDescription = "影片畫面" }, content = content)
    }
}
