package me.momonong.highlightcraft

import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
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
    primary = Color(0xff172025), onPrimary = Color.White, secondary = Color(0xff1d5fbf), onSecondary = Color.White,
    secondaryContainer = Color(0xffe0ebfa), onSecondaryContainer = Color(0xff102c51),
    tertiary = Color(0xff236345), onTertiary = Color.White,
    background = Color(0xfff5f5f2), surface = Color(0xfff5f5f2), surfaceContainerLowest = Color.White,
    surfaceContainerLow = Color(0xfff0f1ee), surfaceContainer = Color(0xffeaece9),
    surfaceContainerHigh = Color(0xffe1e5e2), surfaceContainerHighest = Color(0xffd8ddda),
    surfaceVariant = Color(0xffe8ebe9), onSurface = Color(0xff172025), onBackground = Color(0xff172025),
    onSurfaceVariant = Color(0xff515d61), outline = Color(0xff778387), outlineVariant = Color(0xffd6dad7),
    error = Color(0xff9d2c21), errorContainer = Color(0xffffe7e2), onErrorContainer = Color(0xff65190f),
)
private val dark = darkColorScheme(
    primary = Color(0xffedf1ee), onPrimary = Color(0xff18201d), secondary = Color(0xffa9caff), onSecondary = Color(0xff112d50),
    secondaryContainer = Color(0xff29405c), onSecondaryContainer = Color(0xffecf3ff),
    tertiary = Color(0xff9defbd), onTertiary = Color(0xff153a28),
    background = Color(0xff101312), surface = Color(0xff101312), surfaceContainerLowest = Color(0xff151816),
    surfaceContainerLow = Color(0xff1b201d), surfaceContainer = Color(0xff252c28),
    surfaceContainerHigh = Color(0xff323a35), surfaceContainerHighest = Color(0xff3c4740),
    surfaceVariant = Color(0xff303735), onSurface = Color(0xfff2f5f3), onBackground = Color(0xfff2f5f3),
    onSurfaceVariant = Color(0xffc6d0ca), outline = Color(0xffa1aea5), outlineVariant = Color(0xff56615a),
    error = Color(0xffffb4a5), errorContainer = Color(0xff502820), onErrorContainer = Color(0xffffdad4),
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
            val reader = MediaMetadataRetriever()
            try {
                reader.setDataSource(file.absolutePath)
                reader.getScaledFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC, 640, 360)
            } catch (_: RuntimeException) { null }
            finally { runCatching { reader.release() } }
        }
    }
    Box(modifier.clip(RoundedCornerShape(8.dp)).background(MaterialTheme.colorScheme.surfaceContainer),
        contentAlignment=Alignment.Center) {
        frame?.let { Image(it.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale=ContentScale.Crop) }
            ?: Glyph(Mark.Movie, size=28.dp, ink=MaterialTheme.colorScheme.onSurfaceVariant)
    }
}
