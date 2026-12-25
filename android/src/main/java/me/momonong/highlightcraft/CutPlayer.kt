package me.momonong.highlightcraft

import android.media.MediaPlayer
import android.widget.VideoView
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay

/** Keep the file while either endpoint moves inside its extra footage. Times outside this class
 * are always source times, never relative positions in the preview MP4. */
@Composable
internal fun CutPlayer(
    film: Film, sheet: CutSheet, clip: CandidateCut, actions: CutActions, playhead: (Int) -> Unit,
) {
    var range by remember { mutableStateOf(clip.preview(sheet)) }
    val outside = clip.start < range.start || clip.end > range.end
    LaunchedEffect(clip.start, clip.end) {
        if (outside) {
            delay(180)
            range = clip.preview(sheet)
        }
    }
    var slow by rememberSaveable { mutableStateOf(false) }
    var repeat by rememberSaveable { mutableStateOf(false) }
    var attempt by remember { mutableIntStateOf(0) }
    var media by remember(range, attempt) { mutableStateOf<PlaybackMedia?>(null) }
    var failure by remember(range, attempt) { mutableStateOf<String?>(null) }
    var progress by remember(range, attempt) { mutableStateOf("準備片段…") }
    LaunchedEffect(range, attempt) {
        try {
            media = actions.preview(film, range) { bytes, total ->
                progress = if (total != null && total > 0) "載入 ${bytes * 100 / total}%" else "載入 ${byteLabel(bytes)}"
            }
        } catch (e: CancellationException) { throw e }
        catch (e: Exception) { failure = e.message ?: "無法取得預覽" }
    }
    LaunchedEffect(range, failure, outside) {
        if (media == null || failure != null || outside) playhead(-1)
    }
    val loaded = media
    if (loaded == null || failure != null || outside) {
        Box(Modifier.fillMaxSize().background(Color.Black), contentAlignment = Alignment.Center) {
            Column(Modifier.padding(12.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                Text(failure ?: if (outside) "載入前後畫面…" else progress, color = Color.White)
                if (failure != null) Button(onClick = { attempt++ }) { Text("重試預覽") }
            }
        }
        return
    }
    key(range, attempt) {
        var player by remember { mutableStateOf<VideoView?>(null) }
        var decoder by remember { mutableStateOf<MediaPlayer?>(null) }
        var playing by rememberSaveable { mutableStateOf(true) }
        var position by rememberSaveable { mutableIntStateOf(clip.start) }
        var previousStart by remember { mutableIntStateOf(clip.start) }
        var previousEnd by remember { mutableIntStateOf(clip.end) }
        var dragging by remember { mutableStateOf(false) }
        var seeking by remember { mutableStateOf(false) }
        val lifecycle = LocalLifecycleOwner.current.lifecycle
        val visible by rememberUpdatedState(lifecycle)
        val latestClip by rememberUpdatedState(clip)
        val latestHead by rememberUpdatedState(playhead)
        val lower = clip.start
        val upper = clip.end
        val update = { ms: Int ->
            position = ms.coerceIn(latestClip.start, latestClip.end)
            latestHead(position)
        }
        fun resumeView() {
            val view = player ?: return
            val mp = decoder ?: return
            if (!playing || seeking || dragging || !visible.currentState.isAtLeast(Lifecycle.State.RESUMED)) return
            view.start()
            val speed = if (slow) 0.5f else 1f
            try {
                if (mp.playbackParams.speed != speed) mp.playbackParams = mp.playbackParams.setSpeed(speed)
            } catch (_: IllegalArgumentException) {
                slow = false
            }
        }
        fun seek(ms: Int) {
            val view = player ?: return
            val mp = decoder ?: return
            val target = ms.coerceIn(latestClip.start, latestClip.end - 1)
            update(target)
            if (view.isPlaying) view.pause()
            val relative = (target - range.start).coerceAtLeast(0)
            if (!seeking && view.currentPosition == relative) {
                resumeView()
                return
            }
            seeking = true
            mp.setOnSeekCompleteListener {
                if (decoder === it && player === view) {
                    seeking = false
                    resumeView()
                }
            }
            mp.seekTo(relative.toLong(), MediaPlayer.SEEK_CLOSEST)
        }
        fun toggle() {
            playing = !playing
            if (!playing) player?.pause()
            else if (position >= upper - 30) seek(lower) else resumeView()
        }
        DisposableEffect(lifecycle) {
            val observer = LifecycleEventObserver { _, event ->
                if (event == Lifecycle.Event.ON_PAUSE) player?.pause()
                if (event == Lifecycle.Event.ON_RESUME) resumeView()
            }
            lifecycle.addObserver(observer)
            onDispose {
                lifecycle.removeObserver(observer)
                decoder = null
                player?.stopPlayback()
                player = null
            }
        }
        LaunchedEffect(decoder, lower, upper) {
            if (decoder == null) return@LaunchedEffect
            val newPosition = when {
                lower != previousStart -> lower
                upper != previousEnd -> maxOf(lower, upper - 1250)
                position !in lower until upper -> lower
                else -> position
            }
            previousStart = lower
            previousEnd = upper
            seek(newPosition)
            while (true) {
                val view = player ?: return@LaunchedEffect
                if (!seeking && !dragging && view.isPlaying) {
                    val at = view.currentPosition + range.start
                    if (at >= upper) {
                        view.pause()
                        if (repeat) seek(lower) else { playing = false; update(upper) }
                    } else update(at)
                }
                delay(if (playing) 32 else 120)
            }
        }
        Column(Modifier.fillMaxSize()) {
            Box(Modifier.fillMaxWidth().weight(1f).background(Color.Black), contentAlignment = Alignment.Center) {
                AndroidView(factory = { context ->
                    VideoView(context).also { view ->
                        player = view
                        view.setOnPreparedListener { if (player === view) decoder = it }
                        view.setOnCompletionListener {
                            if (player === view) {
                                if (repeat) seek(latestClip.start)
                                else { playing = false; update(latestClip.end) }
                            }
                        }
                        view.setOnErrorListener { _, _, _ ->
                            if (player === view) failure = "無法播放這段影片。"
                            true
                        }
                        view.setVideoPath(loaded.file.absolutePath)
                    }
                }, modifier = Modifier.fillMaxSize())
                Box(Modifier.matchParentSize().clickable(enabled = decoder != null,
                    onClickLabel = if (playing) "暫停影片" else "播放影片", onClick = ::toggle))
                if (!playing) Surface(shape = MaterialTheme.shapes.large, color = MaterialTheme.colorScheme.surface) {
                    Text(if (position >= upper - 30) "重播" else "暫停中", Modifier.padding(10.dp))
                }
            }
            Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(cutClock(position.coerceIn(lower, upper)), style = MaterialTheme.typography.labelLarge)
                Slider(modifier = Modifier.weight(1f).padding(horizontal = 8.dp)
                    .semantics { contentDescription = "原片播放位置" },
                    enabled = decoder != null, value = position.coerceIn(lower, upper).toFloat(),
                    valueRange = lower.toFloat()..upper.toFloat(),
                    onValueChange = { dragging = true; player?.pause(); update(it.toInt()) },
                    onValueChangeFinished = { dragging = false; seek(position) })
                Text(cutClock(upper), style = MaterialTheme.typography.labelLarge)
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceEvenly) {
                TextButton(onClick = ::toggle, enabled = decoder != null) {
                    Text(if (playing) "暫停" else "播放")
                }
                TextButton(onClick = { playing = true; seek(lower) }, enabled = decoder != null) { Text("重播") }
                TextButton(onClick = { slow = !slow; resumeView() },
                    modifier = Modifier.semantics { contentDescription = "切換慢動作" }) {
                    Text(if (slow) "0.5×" else "1×")
                }
                TextButton(onClick = { repeat = !repeat }) { Text(if (repeat) "循環開" else "循環關") }
            }
        }
    }
}
