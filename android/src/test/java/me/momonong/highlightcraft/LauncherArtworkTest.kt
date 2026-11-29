package me.momonong.highlightcraft

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Shader
import android.graphics.drawable.AdaptiveIconDrawable
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.Drawable
import androidx.test.core.app.ApplicationProvider
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import org.xmlpull.v1.XmlPullParser

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], qualifiers = "mdpi")
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class LauncherArtworkTest {
    @Test fun launcherAndThemedArtworkRemainVisibleAtLauncherSize() {
        val app = ApplicationProvider.getApplicationContext<Application>()
        assertEquals(R.mipmap.ic_launcher, app.applicationInfo.icon)
        val launcher = requireNotNull(app.getDrawable(app.applicationInfo.icon)) as AdaptiveIconDrawable
        val launcherField = app.getColor(R.color.highlightcraft_launcher_field)
        assertEquals(launcherField, (launcher.background as ColorDrawable).color)
        val foregroundInk = Color.rgb(223, 235, 248)
        val field = Color.rgb(46, 57, 70)
        val themedId = app.resources.getXml(app.applicationInfo.icon).use { xml ->
            while (xml.next() != XmlPullParser.END_DOCUMENT) {
                if (xml.eventType == XmlPullParser.START_TAG && xml.name == "monochrome") {
                    return@use xml.getAttributeResourceValue("http://schemas.android.com/apk/res/android", "drawable", 0)
                }
            }
            error("Launcher icon has no monochrome layer")
        }
        assertEquals(R.drawable.highlightcraft_launcher_monochrome, themedId)
        val themedMark = requireNotNull(app.getDrawable(themedId)).mutate()
        themedMark.setTint(foregroundInk)
        val themed = AdaptiveIconDrawable(ColorDrawable(field), themedMark)

        for (size in listOf(48, 144)) {
            val regular = rasterize(launcher, size)
            val mono = rasterize(themed, size)
            assertEquals(0, Color.alpha(regular.getPixel(0, 0)))
            val pixels = IntArray(size * size)
            regular.getPixels(pixels, 0, size, 0, 0, size, size)
            assertTrue(pixels.count { it == launcherField } > pixels.size / 12)
            assertTrue(pixels.count { Color.alpha(it) == 255 && it != launcherField } > pixels.size / 12)
            mono.getPixels(pixels, 0, size, 0, 0, size, size)
            assertTrue(pixels.count { it == foregroundInk } > pixels.size / 15)
            assertTrue(pixels.count { it == field } > pixels.size / 5)
            System.getProperty("HIGHLIGHTCRAFT_SCREENSHOTS")?.let { root ->
                val dir = File(root, "launcher-artwork").apply { mkdirs() }
                for ((name, bitmap) in listOf("launcher" to regular, "themed" to mono,
                    "circle" to circularCrop(regular), "themed-circle" to circularCrop(mono))) {
                    File(dir, "$name-$size.png").outputStream().use {
                        assertTrue(bitmap.compress(Bitmap.CompressFormat.PNG, 100, it))
                    }
                }
            }
        }
    }

    private fun rasterize(drawable: Drawable, size: Int): Bitmap =
        Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888).also { bitmap ->
            drawable.setBounds(0, 0, size, size)
            drawable.draw(Canvas(bitmap))
        }

    private fun circularCrop(source: Bitmap): Bitmap =
        Bitmap.createBitmap(source.width, source.height, Bitmap.Config.ARGB_8888).also { output ->
            val radius = source.width / 2f
            val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                shader = BitmapShader(source, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP)
            }
            Canvas(output).drawCircle(radius, radius, radius, paint)
        }
}
