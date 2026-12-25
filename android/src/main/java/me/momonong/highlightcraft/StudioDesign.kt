package me.momonong.highlightcraft

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

private val light = lightColorScheme(
    primary = Color(0xffa43600), onPrimary = Color.White,
    primaryContainer = Color(0xffff833b), onPrimaryContainer = Color(0xff241409),
    secondary = Color(0xff934019), onSecondary = Color.White,
    secondaryContainer = Color(0xffffe5d4), onSecondaryContainer = Color(0xff612400),
    tertiary = Color(0xff136355), onTertiary = Color.White,
    background = Color(0xfff4f5f7), surface = Color(0xfff4f5f7), surfaceContainerLowest = Color.White,
    surfaceContainerLow = Color(0xffeff0f2), surfaceContainer = Color(0xffe9ebee),
    surfaceContainerHigh = Color(0xffe2e5e9), surfaceContainerHighest = Color(0xffdce0e5),
    surfaceVariant = Color(0xffe8ebef), onSurface = Color(0xff191c20), onBackground = Color(0xff191c20),
    onSurfaceVariant = Color(0xff4c545f), outline = Color(0xff707884), outlineVariant = Color(0xffcdd1d7),
    error = Color(0xffae1738), errorContainer = Color(0xffffe5e8), onErrorContainer = Color(0xff750b23),
)
private val dark = darkColorScheme(
    primary = Color(0xffff9657), onPrimary = Color(0xff2b1607),
    primaryContainer = Color(0xffff833b), onPrimaryContainer = Color(0xff241409),
    secondary = Color(0xffffae79), onSecondary = Color(0xff351703),
    secondaryContainer = Color(0xff50301e), onSecondaryContainer = Color(0xffffd9c1),
    tertiary = Color(0xff83ddc8), onTertiary = Color(0xff09382f),
    background = Color(0xff111316), surface = Color(0xff111316), surfaceContainerLowest = Color(0xff1e2126),
    surfaceContainerLow = Color(0xff191b20), surfaceContainer = Color(0xff25282e),
    surfaceContainerHigh = Color(0xff30343b), surfaceContainerHighest = Color(0xff3a3e46),
    surfaceVariant = Color(0xff2c3037), onSurface = Color(0xfff2f3f5), onBackground = Color(0xfff2f3f5),
    onSurfaceVariant = Color(0xffc1c7d0), outline = Color(0xff9ca3af), outlineVariant = Color(0xff4d525b),
    error = Color(0xffffb1bc), errorContainer = Color(0xff55182a), onErrorContainer = Color(0xffffd9e0),
)

@Composable internal fun CraftTheme(darkTheme: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = if (darkTheme) dark else light, content = content)
}

internal enum class Mark { Folder, Settings, Back, Cloud, Chevron, Movie, Play, Refresh, Fingerprint }

@Composable internal fun Glyph(mark: Mark, modifier: Modifier = Modifier, size: Dp = 22.dp, ink: Color = LocalContentColor.current) {
    Canvas(modifier.size(size)) {
        val u = this.size.minDimension / 24f
        fun point(x: Number, y: Number) = Offset(x.toFloat() * u, y.toFloat() * u)
        fun line(ax: Int, ay: Int, bx: Int, by: Int) =
            drawLine(ink, point(ax, ay), point(bx, by), 1.75f * u, StrokeCap.Round)
        fun outline(p: Path) = drawPath(p, ink, style = Stroke(1.7f * u, cap = StrokeCap.Round, join = StrokeJoin.Round))
        fun poly(vararg xy: Int): Path = Path().apply {
            moveTo(xy[0]*u, xy[1]*u)
            for (i in 2 until xy.size step 2) lineTo(xy[i]*u, xy[i+1]*u)
        }
        when (mark) {
            Mark.Movie -> { outline(poly(3,6,21,6,21,19,3,19,3,6)); line(3,10,21,10); line(7,6,5,10); line(13,6,11,10) }
            Mark.Fingerprint -> {
                outline(Path().apply {
                    moveTo(4*u, 10*u); cubicTo(5*u, 0f, 19*u, 0f, 20*u, 10*u)
                    moveTo(3.5f*u, 15*u); lineTo(3.8f*u, 13*u)
                    moveTo(20*u, 13*u); lineTo(19.5f*u, 16*u)
                    moveTo(6*u, 19*u); cubicTo(8*u, 16*u, 6*u, 9*u, 10*u, 7.5f*u)
                    cubicTo(17*u, 5*u, 18*u, 13*u, 15*u, 20*u)
                    moveTo(12*u, 11*u); cubicTo(12*u, 14*u, 12*u, 18*u, 10*u, 21*u)
                })
            }
            Mark.Folder -> { outline(poly(3,6,9,6,11,8,21,8,21,19,3,19,3,6)) }
            Mark.Chevron -> outline(poly(9,5,16,12,9,19))
            Mark.Back -> { outline(poly(11,5,4,12,11,19)); line(5,12,21,12) }
            Mark.Play -> { val p = poly(8,4,20,12,8,20); p.close(); drawPath(p, ink) }
            Mark.Refresh -> {
                drawArc(ink, -65f, 290f, false, point(4,4), androidx.compose.ui.geometry.Size(16*u,16*u),
                    style=Stroke(1.75f*u,cap=StrokeCap.Round)); outline(poly(13,3,18,4,16,9))
            }
            Mark.Cloud -> {
                val p = Path().apply {
                    moveTo(6*u,18*u); cubicTo(0f,18*u,1*u,10*u,6*u,10*u)
                    cubicTo(6*u,3*u,16*u,2*u,18*u,10*u)
                    cubicTo(24*u,10*u,24*u,18*u,18*u,18*u); close()
                }; outline(p)
            }
            Mark.Settings -> {
                for ((y, knob) in listOf(6 to 8, 12 to 16, 18 to 10)) {
                    line(3,y,knob-3,y); line(knob+3,y,21,y)
                    drawCircle(ink, 2.5f*u, point(knob,y), style=Stroke(1.6f*u))
                }
            }
        }
    }
}

@Composable internal fun SectionTitle(text: String) {
    Text(text, Modifier.semantics { heading() }, style=MaterialTheme.typography.titleMedium, fontWeight=FontWeight.SemiBold)
}

@Composable internal fun Subtext(text: String, modifier: Modifier = Modifier) {
    Text(text, modifier, color=MaterialTheme.colorScheme.onSurfaceVariant, style=MaterialTheme.typography.bodyMedium,
        lineHeight=21.sp)
}

/** A frame of the user's staged video, obtained off the main thread. */
@Composable internal fun FilmFrame(file: File?, modifier: Modifier = Modifier) {
    val frame by produceState<Bitmap?>(null, file) {
        value = null
        if (file != null) value = withContext(Dispatchers.IO) {
            readFilmFrame(640, 360) { setDataSource(file.absolutePath) }
        }
    }
    FrameImage(frame, modifier)
}

@Composable internal fun FrameImage(frame: Bitmap?, modifier: Modifier) {
    Box(modifier.clip(RoundedCornerShape(8.dp)).background(MaterialTheme.colorScheme.surfaceContainer),
        contentAlignment=Alignment.Center) {
        frame?.let { Image(it.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale=ContentScale.Crop) }
            ?: Glyph(Mark.Movie, size=28.dp, ink=MaterialTheme.colorScheme.onSurfaceVariant)
    }
}
