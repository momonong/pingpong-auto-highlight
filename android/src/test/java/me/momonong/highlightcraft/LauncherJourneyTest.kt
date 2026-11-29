package me.momonong.highlightcraft

import android.app.Application
import android.content.Intent
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.v2.runAndroidComposeUiTest
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

@RunWith(RobolectricTestRunner::class)
@Config(sdk=[28], application=Application::class, qualifiers="zh-rTW-w390dp-h844dp-mdpi")
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@OptIn(ExperimentalTestApi::class)
class LauncherJourneyTest {
    @Test fun registeredLauncherOpensTheOfficialDriveApkWithoutWorkspaceLogin() {
        val app=ApplicationProvider.getApplicationContext<Application>()
        val launch=Intent(Intent.ACTION_MAIN).setPackage(app.packageName).addCategory(Intent.CATEGORY_LAUNCHER)
        assertEquals(MainActivity::class.java.name,app.packageManager.resolveActivity(launch,0)?.activityInfo?.name)
        runAndroidComposeUiTest<MainActivity> {
            waitUntil(timeoutMillis=5000) { onAllNodesWithText("選取手機影片").fetchSemanticsNodes().isNotEmpty() }
            onNodeWithText("選取手機影片").assertIsDisplayed()
            onNodeWithText("設定").performClick()
            onNodeWithText("工作區網址").assertDoesNotExist()
            onNodeWithText("電子郵件").assertIsDisplayed()
            onNodeWithText("檢查工作區更新").assertDoesNotExist()
            if (BuildConfig.DRIVE_UPDATE_FILE_ID.isEmpty()) {
                onNodeWithText("在 Google Drive 開啟更新").assertDoesNotExist()
                return@runAndroidComposeUiTest
            }
            onNodeWithText("在 Google Drive 開啟更新").performScrollTo().performClick()
            val intent = runOnIdle { shadowOf(requireNotNull(activity)).nextStartedActivity }
            assertEquals(Intent.ACTION_VIEW, intent.action)
            assertEquals(
                "https://drive.google.com/file/d/${BuildConfig.DRIVE_UPDATE_FILE_ID}/view?usp=drivesdk",
                intent.dataString,
            )
        }
    }
}
