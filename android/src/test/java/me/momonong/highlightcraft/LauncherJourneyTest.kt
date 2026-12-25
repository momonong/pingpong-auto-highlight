package me.momonong.highlightcraft

import android.app.Application
import android.content.Intent
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.v2.runAndroidComposeUiTest
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@Config(sdk=[28], application=Application::class, qualifiers="zh-rTW-w390dp-h844dp-mdpi")
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@OptIn(ExperimentalTestApi::class)
class LauncherJourneyTest {
    @Test fun nativeUpdateIsOnlyInSettingsEvenWhenSignedOut() {
        val app=ApplicationProvider.getApplicationContext<Application>()
        val launch=Intent(Intent.ACTION_MAIN).setPackage(app.packageName).addCategory(Intent.CATEGORY_LAUNCHER)
        assertEquals(MainActivity::class.java.name,app.packageManager.resolveActivity(launch,0)?.activityInfo?.name)
        runAndroidComposeUiTest<MainActivity> {
            waitUntil(timeoutMillis=5000) { onAllNodesWithText("選取手機影片").fetchSemanticsNodes().isNotEmpty() }
            onNodeWithText("選取手機影片").assertIsDisplayed()
            onNodeWithContentDescription("應用程式更新").assertDoesNotExist()
            onNodeWithText("更新").assertDoesNotExist()
            onNodeWithText("應用程式更新").assertDoesNotExist()
            onNodeWithText("設定").performClick()
            onNodeWithText("應用程式更新").assertIsDisplayed()
            onNodeWithText("授權讀取更新檔").assertDoesNotExist()
        }
    }
}
