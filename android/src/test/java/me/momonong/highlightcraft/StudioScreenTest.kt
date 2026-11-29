package me.momonong.highlightcraft

import android.app.Application
import android.content.ComponentName
import android.graphics.Bitmap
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
import java.io.File
import java.util.UUID
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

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

    @Test fun opensUpdateAndKeepsAuthenticationUsableWithLargeTextInDarkMode() = ui {
        setContent {
            CompositionLocalProvider(LocalDensity provides Density(1f,1.6f)) {
                CraftTheme(darkTheme=true) { StudioApp(StudioState(initialized=true),null,StudioActions()) }
            }
        }
        onNodeWithText("設定", substring=false).performClick()
        onNodeWithText("工作區網址").assertIsDisplayed()
        onNodeWithText(CraftApi.DEFAULT_BASE).assertIsDisplayed()
        onNodeWithText("登入工作區").performScrollTo().assertIsNotEnabled()
        onNodeWithText("應用程式更新").performScrollTo().assertIsDisplayed()
        capture("folded-settings-dark-large")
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

    @Test fun updateChecksWithoutWorkspaceOrDriveAndDistinguishesAnUnpublishedFeed() = ui {
        val app = ApplicationProvider.getApplicationContext<Application>()
        var checks = 0
        val updater = UpdateViewModel(app) {
            checks++
            if (checks == 1) null else UpdateRelease(app.packageName, BuildConfig.VERSION_CODE + 1, "0.3.1",
                23_068_672, "0".repeat(64))
        }
        setContent { CraftTheme { UpdateSection(updater) } }
        onNodeWithText("應用程式更新").performClick()
        waitUntil(timeoutMillis = 5000) { onAllNodesWithText("官方更新尚未提供。").fetchSemanticsNodes().isNotEmpty() }
        onNodeWithText("授權讀取更新檔").assertDoesNotExist()
        onNodeWithText("關閉").performClick()
        onNodeWithText("應用程式更新").performClick()
        onNodeWithText("下載更新").assertIsDisplayed()
        assertEquals(2, checks)
        val activityShadow = runOnIdle { shadowOf(requireNotNull(activity)) }
        assertNull(runOnIdle { activityShadow.nextStartedActivity })
        capture("folded-update", onNode(isDialog()))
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
        onNodeWithText("改用 pCloud").performClick()
        onNodeWithText("工作區網址").assertDoesNotExist()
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
        onNodeWithText("工作區帳號").assertIsDisplayed()
        capture("folded-first-login")
        onNodeWithText("工作區網址").performTextReplacement("https://work.test/court")
        onNodeWithText("帳號", substring=false).performTextInput("fixture")
        onNodeWithText("密碼").performTextInput(UUID.randomUUID().toString())
        onNodeWithText("登入工作區").performScrollTo().performClick()
        onNodeWithText("開始匯入").assertIsDisplayed()
        assertNull(imported)
        onNodeWithText("開始匯入").performClick()
        assertEquals(url, imported)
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
