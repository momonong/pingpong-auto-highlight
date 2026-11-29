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
    private val state = StudioState(session=session,initialized=true,films=listOf(draft,training,reviewed))

    @Test fun compactChecksTheFileBeforeUploadingAndReturnsToItsList() = ui {
        var submitted: String? = null
        setContent { CraftTheme { StudioApp(state,null,StudioActions(submit={submitted=it})) } }
        onNodeWithText("我的影片").assertIsDisplayed()
        capture("folded-library")
        onNodeWithText(draft.title).performClick()
        onNodeWithText("上傳這支影片").assertIsDisplayed()
        assertNull(submitted)
        onNodeWithText("上傳這支影片").performClick()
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
        onNodeWithText(training.title).performScrollTo().performClick()
        val detail = onNodeWithText("38%").fetchSemanticsNode().boundsInRoot
        val library = onNodeWithText("我的影片").fetchSemanticsNode().boundsInRoot
        assertTrue(detail.bottom < 382 && library.top >= 396)
    }

    @Test fun opensUpdateAndKeepsAuthenticationUsableWithLargeTextInDarkMode() = ui {
        setContent {
            CompositionLocalProvider(LocalDensity provides Density(1f,1.6f)) {
                CraftTheme(darkTheme=true) { StudioApp(StudioState(initialized=true),null,StudioActions()) }
            }
        }
        onNodeWithText("設定", substring=false).performClick()
        onNodeWithText("工作區網址").assertDoesNotExist()
        onNodeWithText("登入 pCloud").performScrollTo().assertIsNotEnabled()
        onNodeWithText("應用程式更新").performScrollTo().assertIsDisplayed()
        capture("folded-settings-dark-large")
    }

    @Test fun connectedWorkspaceStillOffersItsOwnUpdateCheck() = ui {
        setContent { CraftTheme { StudioApp(state, null, StudioActions()) } }
        onNodeWithText("設定", substring = false).performClick()
        onNodeWithText("應用程式更新").performScrollTo().assertIsDisplayed()
        onNodeWithText("檢查工作區更新").performScrollTo().assertIsDisplayed()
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
        onNodeWithText("工作區網址").performTextInput("https://work.test/court")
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
    private fun AndroidComposeUiTest<ComponentActivity>.capture(name: String) {
        val path=System.getProperty("HIGHLIGHTCRAFT_SCREENSHOTS") ?: return
        val file=File(path,"$name.png")
        file.parentFile?.mkdirs()
        file.outputStream().use { assertTrue(onRoot().captureToImage().asAndroidBitmap().compress(Bitmap.CompressFormat.PNG,100,it)) }
    }
}
