package me.momonong.highlightcraft

import android.app.Activity
import android.app.Application
import android.os.Bundle
import androidx.lifecycle.SavedStateHandle
import android.content.ComponentName
import android.graphics.Bitmap
import android.media.MediaPlayer
import android.view.View
import android.view.ViewGroup
import android.widget.VideoView
import androidx.activity.ComponentActivity
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.width
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.test.*
import androidx.compose.ui.test.v2.runAndroidComposeUiTest
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.dp
import androidx.test.core.app.ApplicationProvider
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import androidx.lifecycle.compose.LocalLifecycleOwner
import java.io.File
import java.util.UUID
import java.util.concurrent.ConcurrentLinkedQueue
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import org.robolectric.shadow.api.Shadow
import org.robolectric.shadows.ShadowVideoView
import kotlinx.coroutines.CompletableDeferred

@RunWith(RobolectricTestRunner::class)
@Config(sdk=[28], application=Application::class, qualifiers="zh-rTW-w375dp-h812dp-mdpi")
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@OptIn(ExperimentalTestApi::class)
class StudioScreenTest {
    private val training = Film("transfer/a","a","週三練球・雙打.mp4",Source.Transfer,"上傳中",
        "384 MiB / 1 GiB","伺服器已確認收到下方顯示的資料量。",0.375f,action=Action.Pause)
    private val reviewed = Film("job/b","b","聯賽決賽・第三局.mp4",Source.Job,"剪輯完成",
        "HighlightCraft 剪輯","成品已備妥，可開啟工作區播放或下載。",1f,action=Action.Workspace,playable=true)
    private val draft = Film("draft/c","c","球館練習賽・第二場.mp4",Source.Draft,"待上傳","742 MiB",
        "這支影片已備妥。",action=Action.Upload)
    private val session = CraftSession("https://work.test/court", "1".repeat(32),"practice","練球帳號",
        "fixture",UUID.randomUUID().toString(), Long.MAX_VALUE)
    private val state = StudioState(session=session,initialized=true,
        films=listOf(draft,training,reviewed.copy(stage = FilmStage.Finished)))

    @Test fun libraryShowsCaptureDateAndTimeBesideTheRightHandFrame() = ui {
        val film = jobFilm(CraftJob("j", "PXL_20261225_082347123.mp4", "completed", 1.0, null, null,
            videos = listOf(HighlightVideo("best_points_reel.mp4", HighlightKind.Reel)),
            recordingDate = "2026-12-25", recordingTime = "08:23:47"))
        val frame = Bitmap.createBitmap(160, 90, Bitmap.Config.ARGB_8888)
        frame.eraseColor(android.graphics.Color.BLUE)
        setContent {
            CraftTheme(darkTheme = true) {
                StudioApp(state.copy(films = listOf(film)), null, StudioActions(thumbnail = { frame }))
            }
        }
        val title = onNodeWithText("2026/12/25 08:23:47", useUnmergedTree = true).assertIsDisplayed()
        val image = onNodeWithTag("film-thumbnail", useUnmergedTree = true).assertIsDisplayed()
        val rect = image.fetchSemanticsNode().boundsInRoot
        assertTrue(title.fetchSemanticsNode().boundsInRoot.right < rect.left)
        assertEquals(16f / 9f, rect.width / rect.height, 0.04f)
        val rendered = image.captureToImage().asAndroidBitmap()
        assertEquals(android.graphics.Color.BLUE, rendered.getPixel(rendered.width / 2, rendered.height / 2))
        capture("library-timestamp-dark")
        onNodeWithText(film.libraryTitle).performClick()
        onNodeWithText("剪輯詳情").assertIsDisplayed()
    }

    @Test fun highlightsAreReachableEvenBeforeTheFirstMatch() = ui {
        setContent { CraftTheme { StudioApp(state.copy(films = emptyList()), null, StudioActions()) } }
        onNodeWithText("比賽精華").performClick()
        onNodeWithText("還沒有可播放的精華").assertIsDisplayed()
        onNodeWithText("回到影片庫").performClick()
        onNodeWithText("選取手機影片").assertIsDisplayed()
    }

    @Test fun onePlayTapStartsAColdClipEvenIfTheActivityPausesBeforeDecodingIsReady() = ui {
        val owner = runOnUiThread {
            object : LifecycleOwner {
                override val lifecycle = LifecycleRegistry(this)
            }.also { it.lifecycle.currentState = Lifecycle.State.RESUMED }
        }
        val download = CompletableDeferred<PlaybackMedia>()
        val point = HighlightVideo("point_001_rank_01.mp4", HighlightKind.Point, 1)
        val match = reviewed.copy(highlights = listOf(point))
        setContent {
            CompositionLocalProvider(LocalLifecycleOwner provides owner) {
                CraftTheme { StudioApp(state.copy(films = listOf(match)), null, StudioActions(
                    preview = { _, _, progress -> progress(10, 20); download.await() },
                )) }
            }
        }
        onNodeWithText("比賽精華").performClick()
        onNodeWithText(match.title).performClick()
        onNodeWithContentDescription("播放第 1 球").performClick()
        onNodeWithText("正在下載剪輯", substring = true).assertIsDisplayed()
        val app = ApplicationProvider.getApplicationContext<Application>()
        runOnIdle { download.complete(PlaybackMedia(File(app.cacheDir, point.filename))) }

        fun findVideo(view: View): VideoView? = when (view) {
            is VideoView -> view
            is ViewGroup -> (0 until view.childCount).firstNotNullOfOrNull { findVideo(view.getChildAt(it)) }
            else -> null
        }
        val video = runOnIdle { requireNotNull(findVideo(requireNotNull(activity).window.decorView)) }
        runOnIdle {
            // A replaced Android video surface clears the native player's start target.
            video.stopPlayback()
            owner.lifecycle.currentState = Lifecycle.State.STARTED
            owner.lifecycle.currentState = Lifecycle.State.RESUMED
            assertFalse(video.isPlaying)
            Shadow.extract<ShadowVideoView>(video).onPreparedListener.onPrepared(MediaPlayer())
        }
        runOnIdle {
            assertTrue("The original play request should still start the video", video.isPlaying)
            owner.lifecycle.currentState = Lifecycle.State.STARTED
            assertFalse(video.isPlaying)
            owner.lifecycle.currentState = Lifecycle.State.RESUMED
            assertTrue(video.isPlaying)

            video.pause()
            owner.lifecycle.currentState = Lifecycle.State.STARTED
            owner.lifecycle.currentState = Lifecycle.State.RESUMED
            assertFalse("A manual pause should stay paused", video.isPlaying)
        }
    }

    @Test @Config(qualifiers="zh-rTW-w840dp-h784dp-mdpi")
    fun previewSelectUnfoldAndShareOnlyTheChosenPoints() = ui {
        val reel = HighlightVideo("best_points_reel.mp4", HighlightKind.Reel)
        val points = (1..3).map { n -> HighlightVideo("point_00${n}_rank_02.mp4", HighlightKind.Point,
            n, n * 20.0, n * 20.0 + 7) }
        val match = reviewed.copy(highlights = listOf(reel) + points, technical = MatchTechnicalData(sourceSeconds = 92.0))
        var wide by mutableStateOf(false)
        var played: String? = null
        var playbackRequests = 0
        var shared = emptyList<String>()
        var saved = emptyList<String>()
        setContent {
            Box(Modifier.width(if (wide) 840.dp else 375.dp).fillMaxHeight()) {
                CraftTheme {
                    StudioApp(state.copy(films = listOf(training, match)), null, StudioActions(
                        preview = { _, video, _ ->
                            played = video?.filename
                            playbackRequests++
                            kotlinx.coroutines.awaitCancellation()
                        },
                        exportHighlights = { _, names, destination, _ ->
                            if (destination == HighlightDestination.Share) shared = names else saved = names
                        },
                    ))
                }
            }
        }
        onNodeWithText("比賽精華").performClick()
        onNodeWithText(training.title).assertDoesNotExist()
        onNodeWithText("整場精華 · 3 段單球").assertIsDisplayed()
        onNodeWithText(match.title).performClick()
        onNodeWithText("合成並分享").assertIsNotEnabled()
        onNodeWithText("儲存影片").assertIsNotEnabled()
        onNodeWithContentDescription("播放第 2 球").performScrollTo().performClick()
        waitForIdle()
        assertEquals(points[1].filename, played)
        runOnUiThread { wide = true }
        onNodeWithContentDescription("比賽播放器").assertIsDisplayed()
        onNodeWithText("關閉播放器").assertIsDisplayed()
        assertEquals(1, playbackRequests)
        runOnUiThread { wide = false }
        onNodeWithText("關閉播放器").performClick()
        onNodeWithText("第 3 球").performScrollTo().performClick()
        onNodeWithText("第 1 球").performScrollTo().performClick()
        capture("point-selection-folded")
        runOnUiThread { wide = true }
        onNodeWithContentDescription("比賽播放器").assertIsDisplayed()
        onNodeWithText("已選 2 球 · 依比賽順序合成 1 支影片").assertIsDisplayed()
        onNodeWithText("合成並分享").assertIsEnabled().performClick()
        val expected = listOf(points.first().filename, points.last().filename)
        assertEquals(expected, shared)
        onNodeWithText("儲存影片").performClick()
        assertEquals(expected, saved)
        capture("point-selection-unfolded")
        onNodeWithText("技術資料").performClick()
        onNodeWithText("原片長度").assertIsDisplayed()
        capture("match-technical-unfolded")
        onNodeWithContentDescription("版面設定").performClick()
        onNodeWithText("播放區寬度").assertIsDisplayed()
        onNodeWithText("間距").assertIsDisplayed()
        onNodeWithText("文字大小").assertIsDisplayed()
        capture("match-layout-controls", onNode(isDialog()))
        onNodeWithText("完成", substring = false).performClick()
        runOnUiThread { wide = false }
        onNodeWithText("原片長度").assertIsDisplayed()
        runOnUiThread { wide = true }
        onNodeWithText("精華", substring = false).performClick()
        onNodeWithText("已選 2 球 · 依比賽順序合成 1 支影片").assertIsDisplayed()
        onNodeWithText("分享整場精華").performScrollTo().performClick()
        assertEquals(listOf(reel.filename), shared)
        onNodeWithText("儲存整場精華").performScrollTo().performClick()
        assertEquals(listOf(reel.filename), saved)
    }

    @Test @Config(qualifiers="zh-rTW-w390dp-h680dp-mdpi")
    fun compactPlayerFitsBetweenItsControlsAndMatchDetails() = ui {
        val reel = HighlightVideo("best_points_reel.mp4", HighlightKind.Reel)
        val match = reviewed.copy(highlights = listOf(reel))
        setContent {
            CompositionLocalProvider(LocalDensity provides Density(1f, 1.5f)) {
                CraftTheme { StudioApp(state.copy(films = listOf(match)), null, StudioActions(
                    preview = { _, _, _ -> kotlinx.coroutines.awaitCancellation() },
                )) }
            }
        }
        onNodeWithText("比賽精華").performClick()
        onNodeWithText(match.title).performClick()
        onNodeWithText("播放整場精華").performClick()
        val controls = onNodeWithText("關閉播放器").fetchSemanticsNode().boundsInRoot
        val frame = onNodeWithContentDescription("影片畫面").fetchSemanticsNode().boundsInRoot
        val detail = onNodeWithText(match.title).fetchSemanticsNode().boundsInRoot
        assertTrue(frame.width > 0 && frame.height > 0)
        assertTrue(controls.bottom < frame.top && frame.bottom < detail.top)
        capture("compact-player-controls-fit")
    }

    @Test @Config(qualifiers="zh-rTW-w840dp-h784dp-mdpi")
    fun unfoldedDarkReviewGivesTheVideoTheWiderPaneAndKeepsItsAspectRatio() = ui {
        val reel = HighlightVideo("best_points_reel.mp4", HighlightKind.Reel)
        val point = HighlightVideo("point_001_rank_01.mp4", HighlightKind.Point, 1, 12.0, 24.0,
            rallyStart = 13.5, rallyEnd = 22.0, score = 0.873)
        val match = reviewed.copy(highlights = listOf(reel, point))
        setContent { CraftTheme(darkTheme = true) { StudioApp(state.copy(films = listOf(match)), null, StudioActions()) } }

        onNodeWithText("比賽精華").performClick()
        onNodeWithText(match.title).performClick()

        val frame = onNodeWithContentDescription("影片畫面").fetchSemanticsNode().boundsInRoot
        val detail = onNodeWithText(match.title).fetchSemanticsNode().boundsInRoot
        assertTrue(frame.width > onRoot().fetchSemanticsNode().boundsInRoot.width / 2)
        assertEquals(16f / 9f, frame.width / frame.height, 0.02f)
        assertTrue(frame.right < detail.left)
        onNodeWithText("原片剪輯 0:12.000–0:24.000").assertIsDisplayed()
        onNodeWithText("回合 0:13.500–0:22.000").assertIsDisplayed()
        onNodeWithText("精彩度 0.873").assertIsDisplayed()
        onNodeWithContentDescription("前置緩衝 1.5 秒，後置緩衝 2 秒").assertIsDisplayed()
        capture("match-review-unfolded-dark")
    }

    @Test @Config(qualifiers="zh-rTW-w390dp-h680dp-mdpi")
    fun theCoverSwitchesBetweenTheRallyAndPaddingBelowTheSameClip() = ui {
        val reel = HighlightVideo("best_points_reel.mp4", HighlightKind.Reel)
        val point = HighlightVideo("point_001_rank_01.mp4", HighlightKind.Point, 1, 12.0, 24.0,
            rallyStart = 13.5, rallyEnd = 22.0, score = 0.873)
        val match = reviewed.copy(highlights = listOf(reel, point))
        var requests = 0
        setContent { CraftTheme { StudioApp(state.copy(films = listOf(match)), null, StudioActions(
            preview = { _, _, _ -> requests++; kotlinx.coroutines.awaitCancellation() },
        )) } }

        onNodeWithText("比賽精華").performClick()
        onNodeWithText(match.title).performClick()
        onNodeWithContentDescription("播放第 1 球").performScrollTo().performClick()

        val frame = onNodeWithContentDescription("影片畫面").fetchSemanticsNode().boundsInRoot
        val original = onNodeWithText("原回合")
        val padded = onNodeWithText("重剪緩衝版")
        assertTrue(frame.bottom < original.fetchSemanticsNode().boundsInRoot.top)
        padded.assertIsSelected()
        original.performClick().assertIsSelected()
        padded.performClick().assertIsSelected()
        assertEquals(1, requests)
        val footer = onNodeWithText("勾選想放進精華的好球").fetchSemanticsNode().boundsInRoot
        val padding = onNodeWithText("實際保留 · 前 1.5 秒 · 後 2 秒")
            .assertIsDisplayed().fetchSemanticsNode().boundsInRoot
        assertTrue(padding.bottom < footer.top)
        onNodeWithText("精彩度 0.873").assertIsDisplayed()
        onNodeWithContentDescription("播放第 1 球").assertIsDisplayed().assertHasClickAction()
        capture("match-review-cover-padding")
    }

    @Test fun aPointOnlyResultCanBeSharedAndAFailedPreparationCanBeRetried() = ui {
        val point = HighlightVideo("clip_01.mp4", HighlightKind.Point, 1)
        val match = reviewed.copy(highlights = listOf(point))
        var attempts = 0
        setContent {
            CraftTheme { StudioApp(state.copy(films = listOf(match)), null, StudioActions(
                exportHighlights = { _, names, _, _ ->
                    assertEquals(listOf(point.filename), names)
                    if (++attempts == 1) throw java.io.IOException("下載中斷")
                },
            )) }
        }
        onNodeWithText(match.title).performClick()
        onNodeWithText("挑球與分享").performClick()
        onNodeWithText("播放整場精華").assertDoesNotExist()
        onNodeWithText("第 1 球").performClick()
        onNodeWithText("分享這一球").performClick()
        onNodeWithText("下載中斷").assertIsDisplayed()
        onNodeWithText("分享這一球").performClick()
        assertEquals(2, attempts)
    }

    @Test fun highlightsCanLoadAnOlderMatchEvenWhenTheRecentPageHasNoClips() = ui {
        var live by mutableStateOf(state.copy(films = listOf(training), hasEarlierJobs = true))
        val older = reviewed.copy(highlights = listOf(HighlightVideo("best_points_reel.mp4", HighlightKind.Reel)))
        setContent {
            CraftTheme { StudioApp(live, null, StudioActions(earlierJobs = {
                live = live.copy(films = live.films + older, hasEarlierJobs = false)
            })) }
        }
        onNodeWithText("比賽精華").performClick()
        onNodeWithText("這批比賽還沒有可播放的精華").assertIsDisplayed()
        onNodeWithText("載入更早的比賽").performClick()
        onNodeWithText(older.title).performClick()
        onNodeWithText("播放整場精華").assertIsDisplayed()
        onNodeWithText("這場比賽只有整場精華。").assertIsDisplayed()
    }

    @Test fun compactChecksTheFileBeforeUploadingAndReturnsToItsList() = ui {
        var submitted: String? = null
        setContent { CraftTheme { StudioApp(state,null,StudioActions(submit={submitted=it})) } }
        onNodeWithText("我的影片").assertIsDisplayed()
        capture("folded-library")
        onNodeWithText(draft.title).performClick()
        onNodeWithText("送至剪輯主機").assertIsDisplayed()
        assertNull(submitted)
        onNodeWithText("送至剪輯主機").performClick()
        assertEquals(draft.id,submitted)
        runOnUiThread { activity?.onBackPressedDispatcher?.onBackPressed() }
        onNodeWithText("我的影片").assertIsDisplayed()
    }

    @Test @Config(qualifiers="zh-rTW-w840dp-h784dp-mdpi")
    fun expandingKeepsTheFocusedTransferAndShowsTwoSeparatePanes() = ui {
        var wide by mutableStateOf(false)
        var paused: String? = null
        setContent {
            Box(Modifier.width(if (wide) 840.dp else 390.dp).fillMaxHeight()) {
                CraftTheme { StudioApp(state,null,StudioActions(transfer={id,pause -> if(pause) paused=id})) }
            }
        }
        onNodeWithText(training.title).performClick()
        onNodeWithText("38%").assertIsDisplayed()
        onNodeWithText("我的影片").assertDoesNotExist()
        runOnUiThread { wide=true }
        onNodeWithText("我的影片").assertIsDisplayed()
        onNodeWithText("38%").assertIsDisplayed()
        assertTrue(onNodeWithText("我的影片").fetchSemanticsNode().boundsInRoot.right <
            onNodeWithText("38%").fetchSemanticsNode().boundsInRoot.left)
        capture("unfolded-progress")
        onNodeWithText("暫停上傳").performClick()
        assertEquals(training.id,paused)
        runOnUiThread { wide=false }
        onNodeWithText("38%").assertIsDisplayed()
    }

    @Test @Config(qualifiers="zh-rTW-w840dp-h784dp-mdpi")
    fun tabletopSeparatesTheControlsFromTheDetailAtTheFold() = ui {
        setContent { CraftTheme { StudioApp(state,Fold(false,382,396),StudioActions()) } }
        val library = onNodeWithText("我的影片").fetchSemanticsNode().boundsInRoot
        onNode(hasText("進行中") and hasClickAction()).performClick()
        onNodeWithContentDescription("影片清單").performScrollToNode(hasText(training.title))
        onNodeWithText(training.title).performClick()
        val detail = onNodeWithText("38%").fetchSemanticsNode().boundsInRoot
        assertTrue(detail.bottom < 382 && library.top >= 396)
        capture("tabletop-progress")
    }

    @Test fun signedInLibraryKeepsUpdatesInSettingsAcrossTabs() = ui {
        setContent { CraftTheme(darkTheme = true) { StudioApp(state, null, StudioActions()) } }
        onNodeWithText("更新").assertDoesNotExist()
        onNodeWithText("設定").assertIsDisplayed()
        capture("folded-library-dark")
        onNodeWithText("比賽精華").performClick()
        onNodeWithText("更新").assertDoesNotExist()
        onNodeWithText("設定").performClick()
        onNodeWithText("應用程式更新").assertIsDisplayed().assertHasClickAction()
    }

    @Test fun compactHeaderKeepsSettingsReachableAtDoubleTextSizeWithoutAnimations() = ui {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val global = android.provider.Settings.Global.ANIMATOR_DURATION_SCALE
        val previous = android.provider.Settings.Global.getString(app.contentResolver, global)
        try {
            android.provider.Settings.Global.putFloat(app.contentResolver, global, 0f)
            setContent {
                CompositionLocalProvider(LocalDensity provides Density(1f, 2f)) {
                    CraftTheme { StudioApp(state, null, StudioActions()) }
                }
            }
            onNodeWithText("設定").assertIsDisplayed().performClick()
            onNodeWithText("應用程式更新").assertIsDisplayed().assertHasClickAction()
            capture("settings-double-text")
        } finally {
            android.provider.Settings.Global.putString(app.contentResolver, global, previous)
        }
    }

    @Test fun opensUpdateAndKeepsAuthenticationUsableWithLargeTextInDarkMode() = ui {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val updater = UpdateViewModel(app, SavedStateHandle()) { null }
        setContent {
            CompositionLocalProvider(LocalDensity provides Density(1f,1.6f)) {
                CraftTheme(darkTheme=true) { StudioApp(StudioState(initialized=true),null,StudioActions(),updater) }
            }
        }
        onNodeWithText("設定", substring=false).performClick()
        val update = onNodeWithText("應用程式更新")
        update.assertIsDisplayed().assertHasClickAction()
        val updateBounds = update.getUnclippedBoundsInRoot()
        assertTrue(updateBounds.bottom - updateBounds.top >= 48.dp)
        onNodeWithText("版本 ${BuildConfig.VERSION_NAME}").assertIsDisplayed()
        onNodeWithText("伺服器網址").assertDoesNotExist()
        onNodeWithText(CraftApi.DEFAULT_BASE).assertDoesNotExist()
        onNodeWithText("密碼").assertDoesNotExist()
        onNodeWithText("Build", substring=true).assertDoesNotExist()
        onNodeWithText("連結這支手機").performScrollTo().assertIsDisplayed()
        capture("folded-settings-dark-large")
        onNodeWithText("其他登入方式").performScrollTo().performClick()
        onNode(hasText("使用帳號登入") and hasClickAction()).performScrollTo().assertIsNotEnabled()
        update.performScrollTo().performClick()
        waitUntil(timeoutMillis = 5000) { onAllNodesWithText("官方更新尚未提供。").fetchSemanticsNodes().isNotEmpty() }
    }

    @Test @Config(qualifiers = "zh-rTW-w840dp-h420dp-land-mdpi")
    fun theLandscapeSettingsKeepVersionAndSignedInWorkspaceVisible() = ui {
        setContent { CraftTheme(darkTheme = false) { StudioApp(state, null, StudioActions()) } }
        onNodeWithText("設定", substring = false).performClick()
        onNodeWithText("應用程式更新").assertIsDisplayed()
        onNodeWithText("已登入").assertIsDisplayed()
        onNodeWithText(session.displayName).assertIsDisplayed()
        capture("settings-landscape-signed-in")
        onNodeWithText("登出").performScrollTo().performClick()
        onNodeWithText("登出這個帳號？").assertIsDisplayed()
        onNodeWithText("取消").performClick()
        onNodeWithText("已登入").assertIsDisplayed()
    }

    @Test fun driveBatchSendsOnlyTheCheckedOriginals() = ui {
        val first = draft.copy(driveOriginal = DriveOriginal(draft.id, draft.title, 20))
        val second = training.copy(driveOriginal = DriveOriginal(training.id, training.title, 30))
        var sent: List<String> = emptyList()
        setContent { CraftTheme { StudioApp(StudioState(initialized = true, films = listOf(first, second, reviewed)),
            null, StudioActions(saveToDrive = { sent = it })) } }
        onNodeWithText("選取多支影片").performClick()
        onNodeWithText("交給 Drive App（0）").assertIsNotEnabled()
        onNode(hasText(second.title) and hasAnyAncestor(isDialog())).performClick()
        onNodeWithText("交給 Drive App（1）").performClick()
        assertEquals(listOf(second.key), sent)
    }

    @Test fun permissionReturnAfterRecreationContinuesToRevalidateTheCachedApk() = ui {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val cached = File(app.cacheDir, "$VERIFIED_UPDATE_DIRECTORY/highlightcraft-update-123456.apk")
        cached.parentFile?.mkdirs()
        cached.writeText("invalid")
        val pending = Bundle().apply {
            putInt("code", BuildConfig.VERSION_CODE + 1)
            putLong("bytes", cached.length())
            putString("name", BuildConfig.VERSION_NAME)
            putString("sha256", "0".repeat(64))
            putString("file", cached.name)
            putString("action", UpdateSystemAction.SETTINGS.name)
        }
        shadowOf(app.packageManager).setCanRequestPackageInstalls(false)
        val updater = UpdateViewModel(app, SavedStateHandle(mapOf("pending-system-update" to pending))) { null }
        setContent { CraftTheme { UpdatePrompt(updater, true) {} } }
        onNodeWithText("允許安裝").assertIsNotEnabled()
        runOnIdle {
            shadowOf(app.packageManager).setCanRequestPackageInstalls(true)
            updater.onSystemReturn(Activity.RESULT_CANCELED, null)
        }
        waitUntil(timeoutMillis = 5000) {
            onAllNodesWithText("更新檔案的 SHA-256 校驗失敗。").fetchSemanticsNodes().isNotEmpty()
        }
        assertFalse(cached.exists())
    }

    @Test fun updateChecksWithoutWorkspaceOrDriveAndDistinguishesAnUnpublishedFeed() = ui {
        val app = ApplicationProvider.getApplicationContext<Application>()
        var checks = 0
        val updater = UpdateViewModel(app, SavedStateHandle()) {
            checks++
            if (checks == 1) null else UpdateRelease(app.packageName, BuildConfig.VERSION_CODE + 1, "0.3.1",
                23_068_672, "0".repeat(64), listOf("改善折疊螢幕閱讀體驗。"))
        }
        setContent { CraftTheme { StudioApp(StudioState(initialized = true), null, StudioActions(), updater) } }
        onNodeWithText("設定").performClick()
        onNodeWithText("應用程式更新").performClick()
        waitUntil(timeoutMillis = 5000) { onAllNodesWithText("官方更新尚未提供。").fetchSemanticsNodes().isNotEmpty() }
        onNodeWithText("授權讀取更新檔").assertDoesNotExist()
        onNodeWithText("關閉").performClick()
        onNodeWithText("應用程式更新").performClick()
        onNodeWithText("發現新版本 0.3.1").assertIsDisplayed()
        onNodeWithText("目前版本 ${BuildConfig.VERSION_NAME}").assertIsDisplayed()
        onNodeWithText("Build", substring = true).assertDoesNotExist()
        onNodeWithText("改善折疊螢幕閱讀體驗。").assertIsDisplayed()
        onNodeWithText("立即更新").assertIsDisplayed()
        assertEquals(2, checks)
        val activityShadow = runOnIdle { shadowOf(requireNotNull(activity)) }
        assertNull(runOnIdle { activityShadow.nextStartedActivity })
        capture("folded-update", onNode(isDialog()))
    }

    @Test fun updateRetriesOnceAfterAnOfficialWorkspaceRelogin() = ui {
        val app = ApplicationProvider.getApplicationContext<Application>()
        val release = UpdateRelease(app.packageName, BuildConfig.VERSION_CODE + 1, "0.5.1", 3, "0".repeat(64))
        fun workspaceLogin(cookie: String) = CraftSession(OFFICIAL_UPDATE_BASE, "1".repeat(32),
            "practice", "練球帳號", "fixture", cookie, Long.MAX_VALUE)
        val requests = ConcurrentLinkedQueue<String>()
        val client = UpdateClient(app.packageName, OkHttpClient.Builder().addInterceptor { chain ->
            val request = chain.request()
            assertEquals("/pingpong/static/mobile/highlightcraft-${release.versionCode}.apk", request.url.encodedPath)
            requests.add(requireNotNull(request.header("Cookie")))
            Response.Builder().request(request).protocol(Protocol.HTTP_1_1)
                .code(401).message("Unauthorized").body("".toResponseBody()).build()
        }.build())
        val updater = UpdateViewModel(app, SavedStateHandle(), client, isCurrentSession = { true }) { release }
        val rejected = workspaceLogin("stale")
        var session by mutableStateOf<CraftSession?>(rejected)
        var open by mutableStateOf(true)
        var reloginRequests = 0
        setContent {
            CraftTheme {
                LaunchedEffect(Unit) { updater.openPrompt() }
                UpdatePrompt(updater, open, session, onReauthenticate = {
                    if (reloginRequests == 0) assertSame(rejected, it)
                    reloginRequests++
                    open = false
                }, onResumeUpdate = { open = true }) { open = false }
            }
        }
        onNodeWithText("立即更新").performClick()
        waitUntil(timeoutMillis = 5000) { onAllNodesWithText("重新登入").fetchSemanticsNodes().isNotEmpty() }
        onNodeWithText("重新登入").performClick()
        runOnUiThread { session = workspaceLogin("stale") }
        waitForIdle()
        assertEquals(listOf("fixture=stale"), requests.toList())
        runOnUiThread { session = workspaceLogin("fresh") }
        waitUntil(timeoutMillis = 5000) { onAllNodesWithText("重新登入").fetchSemanticsNodes().isNotEmpty() }
        assertEquals(listOf("fixture=stale", "fixture=fresh"), requests.toList())
        onNodeWithText("重新登入").performClick()
        runOnUiThread { session = workspaceLogin("third") }
        waitUntil(timeoutMillis = 5000) { onAllNodesWithText("立即更新").fetchSemanticsNodes().isNotEmpty() }
        assertEquals(2, reloginRequests)
        assertEquals(listOf("fixture=stale", "fixture=fresh"), requests.toList())
    }

    @Test fun filtersCompletedClipsAndShowsArchiveStatusSeparately() = ui {
        val job = reviewed.copy(stage = FilmStage.Finished, archiveUploadId = "a".repeat(32),
            archive = CraftDriveArchive(CraftArchiveStatus.Failed, null))
        var retried: String? = null
        setContent { CraftTheme { StudioApp(state.copy(films = listOf(draft, training, job)), null,
            StudioActions(retryArchive = { retried = it })) } }
        onNode(hasText("已完成") and hasClickAction()).performClick()
        onNodeWithText(draft.title).assertDoesNotExist()
        onNodeWithText(job.title).performClick()
        onNodeWithText("播放剪輯").assertIsDisplayed()
        onNodeWithText("歸檔失敗").assertIsDisplayed()
        onNodeWithText("重試歸檔").performClick()
        assertEquals(job.archiveUploadId, retried)
        capture("folded-completed-archive")
    }

    @Test fun connectedShareDefaultsToServerDriveArchiveAndEditing() = ui {
        val original = draft.copy(driveOriginal = DriveOriginal(draft.id, draft.title, 20))
        var submitted: String? = null
        setContent { CraftTheme {
            StudioApp(state.copy(films = listOf(original), suggestedKey = original.key, driveArchiveEnabled = true), null,
                StudioActions(submit = { submitted = it }))
        } }
        onNodeWithText("歸檔原片並送剪輯").assertIsDisplayed()
        onNodeWithText("在 Drive App 手動儲存").assertDoesNotExist()
        capture("folded-share-archive")
        onNodeWithText("歸檔原片並送剪輯").performClick()
        assertEquals(original.id, submitted)
    }

    @Test fun cloudLoginWorksWithoutAnAddressAndShowsThePrivateVideoDestination() = ui {
        val account = PCloudAccount(PCloudRegion.EU, 210, "owner@example.test", "fixture")
        var live by mutableStateOf(StudioState(initialized = true))
        var login: String? = null
        setContent {
            CraftTheme { StudioApp(live, null, StudioActions(connectCloud = { email, password ->
                login = email
                password.fill('\u0000')
                live = live.copy(session = CraftSession.fromCloud(account))
            })) }
        }
        onNodeWithText("設定", substring = false).performClick()
        onNodeWithText("其他登入方式").performScrollTo().performClick()
        onNodeWithText("改用 pCloud").performScrollTo().performClick()
        onNodeWithText("伺服器網址").assertDoesNotExist()
        capture("pcloud-login")
        onNodeWithText("電子郵件").performTextInput(account.email)
        onNodeWithText("密碼").performTextInput("synthetic-only")
        onNodeWithText("登入 pCloud").performScrollTo().performClick()
        assertEquals(account.email, login)
        onNodeWithText(CLOUD_FOLDER_LABEL).performScrollTo().assertIsDisplayed()
        onNodeWithText("檢查工作區更新").assertDoesNotExist()
    }

    @Test fun aDriveShareRequiresConfirmationAndPreservesItsLinkThroughLogin() = ui {
        val url="https://drive.google.com/file/d/fixtureid1234567890/view"
        var live by mutableStateOf(StudioState(initialized=true,openSharedDrive=true,incomingLink=url))
        var imported: String? = null
        setContent {
            CraftTheme { StudioApp(live,null,StudioActions(
                openedDrive={live=live.copy(openSharedDrive=false)},offerLink={live=live.copy(incomingLink=it)},
                importLink={imported=it}, connect={_,_,_ -> live=live.copy(session=session)},
            )) }
        }
        onNodeWithText("登入後匯入").performClick()
        onNodeWithText("登入與安全").assertIsDisplayed()
        onNodeWithText("伺服器網址").assertDoesNotExist()
        onNodeWithText("其他登入方式").performScrollTo().performClick()
        onNodeWithText("使用其他主機").performScrollTo().performClick()
        capture("folded-first-login")
        onNodeWithText("伺服器網址").performTextReplacement("https://work.test/court")
        onNodeWithText("帳號", substring=false).performTextInput("fixture")
        onNodeWithText("密碼").performTextInput(UUID.randomUUID().toString())
        onNode(hasText("使用帳號登入") and hasClickAction()).performScrollTo().performClick()
        onNodeWithText("開始匯入").assertIsDisplayed()
        assertNull(imported)
        onNodeWithText("開始匯入").performClick()
        assertEquals(url, imported)
    }

    @Test fun phoneLinkRequiresWebApprovalAndKeepsAccountFieldsCollapsed() = ui {
        var live by mutableStateOf(StudioState(initialized = true))
        var opened = 0
        var requested = 0
        setContent { CraftTheme { StudioApp(live, null, StudioActions(
            phoneLogin = { requested++; live = live.copy(phoneCode = "DC031B") },
            openPhoneApproval = { opened++ },
            cancelPhoneLink = { live = live.copy(phoneCode = null) },
        )) } }
        onNodeWithText("連結這支手機").performClick()
        onNodeWithText("DC031B").assertIsDisplayed()
        onNodeWithText("帳號").assertDoesNotExist()
        onNodeWithText("伺服器網址").assertDoesNotExist()
        onNodeWithText("密碼").assertDoesNotExist()
        capture("phone-approval")
        onNodeWithText("開啟授權頁面").performClick()
        assertEquals(1, opened)
        assertEquals(1, requested)
        onNodeWithText("取消連結").performScrollTo().performClick()
        onNodeWithText("DC031B").assertDoesNotExist()
    }

    @Test fun linkedPhoneHasOneTapLoginAndNoServerForm() = ui {
        var prompts = 0
        setContent {
            CraftTheme { StudioApp(StudioState(initialized = true, phoneLinked = true), null,
                StudioActions(phoneLogin = { prompts++ })) }
        }
        onNodeWithText("指紋登入").performClick()
        assertEquals(1, prompts)
        onNodeWithText("密碼").assertDoesNotExist()
        onNodeWithText("伺服器網址").assertDoesNotExist()
        capture("fingerprint-library")
        onNodeWithText("設定").performClick()
        onNodeWithText("指紋登入").performScrollTo().performClick()
        assertEquals(2, prompts)
        capture("fingerprint-settings")
    }

    @Test fun existingOfficialAccountCanEnrollWithoutTypingAPassword() = ui {
        val signed = CraftSession(OFFICIAL_UPDATE_BASE, "1".repeat(32), "practice", "練球帳號",
            "fixture", UUID.randomUUID().toString(), Long.MAX_VALUE)
        var live by mutableStateOf(StudioState(initialized = true, session = signed))
        setContent {
            CraftTheme { StudioApp(live, null, StudioActions(phoneLogin = {
                live = live.copy(phoneLinked = true)
            })) }
        }
        onNodeWithText("啟用指紋登入").performClick()
        onNodeWithText("設定").performClick()
        onNodeWithText("指紋登入已啟用").assertIsDisplayed()
        onNodeWithText("密碼").assertDoesNotExist()
        onNodeWithText(CraftApi.DEFAULT_BASE).assertDoesNotExist()
        capture("fingerprint-ready")
    }

    @Test fun decisionsAndTrimsAreExplicitBeforeRendering() = ui {
        val pending = reviewed.copy(playable = false, candidateCount = 2, status = "待挑球")
        val first = CandidateCut("c1", 1, 1000, 7900, 1000, 7900, "pending", "scene-filtered", false, .27, "warm_up_drill")
        val second = first.copy(id = "c2", number = 2, start = 8000, end = 12000, watch = true)
        var sheet = CutSheet("a".repeat(32), 0, 48000, 300, 90000, listOf(first, second))
        val file = CompletableDeferred<PlaybackMedia>()
        var rendered: CutSheet? = null
        val api = CutActions(loadOrSave = { _, edit ->
            if (edit != null) sheet = sheet.copy(revision = sheet.revision + 1, clips = sheet.clips.map {
                if (it.id == edit.id) it.copy(start = edit.start, end = edit.end, decision = edit.decision) else it
            })
            sheet
        }, render = { _, saved -> rendered = saved }, preview = { _, _, _ -> file.await() })
        setContent { CraftTheme { StudioApp(state.copy(films = listOf(pending)), null, StudioActions(cuts = api)) } }
        onNodeWithText("比賽精華").performClick()
        onNodeWithText(pending.title).performClick()
        onNodeWithText("輸出精華").assertIsNotEnabled()
        onNodeWithText("Garmin 標記", substring = true).assertExists()
        capture("candidate-inbox")
        onNodeWithText("模型判為暖身", substring = true).performClick()
        onNodeWithText("調整剪點").performClick()
        onNodeWithContentDescription("起點提前0.1 秒").performScrollTo().performClick()
        onNodeWithContentDescription("終點延後1.0 秒").performScrollTo().performClick()
        capture("candidate-trim")
        onNodeWithText("保留並看下一球").performScrollTo().performClick()
        onNodeWithText("第 2 球 · 待決定").assertExists()
        onNodeWithText("上一球").performScrollTo().performClick()
        onNodeWithText("改回待決定").performScrollTo().performClick()
        onNodeWithText("輸出精華").assertIsNotEnabled()
        onNodeWithText("保留並看下一球").performScrollTo().performClick()
        runOnIdle {
            assertEquals(900, sheet.clips[0].start)
            assertEquals(8900, sheet.clips[0].end)
            assertEquals("keep", sheet.clips[0].decision)
            assertEquals("pending", sheet.clips[1].decision)
            assertNull(rendered)
        }
        onNodeWithText("輸出精華").performClick()
        onNodeWithText("確認輸出").performClick()
        runOnIdle { assertEquals(sheet, rendered) }
    }

    @Test @Config(qualifiers = "zh-rTW-w884dp-h412dp-land-night-mdpi")
    fun darkLandscapeAllowsAddingMissedRalliesBySourceTime() = ui {
        val pending = reviewed.copy(playable = false, candidateCount = 0)
        val empty = CutSheet("a".repeat(32), 0, 3000000, 300, 90000, emptyList())
        val never = CompletableDeferred<PlaybackMedia>()
        setContent { CraftTheme(darkTheme = true) { CutEditor(pending, CutActions(
            loadOrSave = { _, edit ->
                if (edit == null) empty else empty.copy(revision = 1, clips = listOf(
                    CandidateCut("m1", 1, edit.start, edit.end, edit.start, edit.end,
                        "pending", "manual", false, null, null)))
            }, render = { _, _ -> fail() }, preview = { _, _, _ -> never.await() }
        ), null) {} } }
        onNodeWithText("＋ 補一球").performClick()
        onNode(hasSetTextAction()).performTextInput("40:21")
        onNodeWithText("新增候選").performClick()
        onNodeWithText("手動補球").assertExists()
        onNodeWithText("起點  40:16.0").assertExists()
        capture("manual-landscape")
    }

    private fun ui(block: suspend AndroidComposeUiTest<ComponentActivity>.() -> Unit) {
        val context=ApplicationProvider.getApplicationContext<Application>()
        shadowOf(context.packageManager).addActivityIfNotPresent(ComponentName(context,ComponentActivity::class.java))
        runAndroidComposeUiTest<ComponentActivity> { block() }
    }
    private fun AndroidComposeUiTest<ComponentActivity>.capture(name: String, node: SemanticsNodeInteraction = onRoot()) {
        val path=System.getProperty("HIGHLIGHTCRAFT_SCREENSHOTS") ?: return
        val file=File(path,"$name.png")
        file.parentFile?.mkdirs()
        file.outputStream().use { assertTrue(node.captureToImage().asAndroidBitmap().compress(Bitmap.CompressFormat.PNG,100,it)) }
    }
}
