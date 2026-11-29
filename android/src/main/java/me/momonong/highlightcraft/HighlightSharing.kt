package me.momonong.highlightcraft

import android.content.ClipData
import android.content.ClipDescription
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import androidx.core.content.FileProvider
import java.io.File
import java.util.UUID
import java.util.concurrent.TimeUnit

class HighlightShareProvider : FileProvider()

internal class PreparedHighlightShare(val chooser: Intent, private val directory: File) {
    fun discard() { directory.deleteRecursively() }
}

internal fun pruneHighlightShares(cacheDir: File) {
    val expiry = System.currentTimeMillis() - TimeUnit.DAYS.toMillis(1)
    File(cacheDir, "shared-highlights").listFiles()?.filter { it.lastModified() < expiry }
        ?.forEach { it.deleteRecursively() }
}

internal fun prepareHighlightShare(
    context: Context,
    matchName: String,
    selection: List<HighlightVideo>,
    download: (HighlightVideo, File) -> Unit,
): PreparedHighlightShare {
    require(selection.isNotEmpty() && selection.all { it.kind != HighlightKind.Other }) { "請先選擇要分享的精華。" }
    pruneHighlightShares(context.cacheDir)
    val directory = File(context.cacheDir, "shared-highlights/${UUID.randomUUID()}")
    check(directory.mkdirs()) { "無法建立分享影片的暫存空間。" }
    try {
        val match = matchName.substringBeforeLast('.', matchName).replace(Regex("""[/\\\p{Cntrl}]"""), "_")
            .trim().take(72).ifBlank { "桌球比賽" }
        val uris = ArrayList(selection.distinctBy { it.filename }.mapIndexed { index, video ->
            val file = File(directory, "${index + 1}.mp4")
            download(video, file)
            check(file.isFile && file.length() > 0) { "影片尚未下載完成，請重試。" }
            FileProvider.getUriForFile(context, "${context.packageName}.highlights", file, "$match・${video.label}.mp4")
        })
        val clips = ClipData(ClipDescription(match, arrayOf("video/mp4")), ClipData.Item(uris.first()))
        uris.drop(1).forEach { clips.addItem(ClipData.Item(it)) }
        val send = Intent(if (uris.size == 1) Intent.ACTION_SEND else Intent.ACTION_SEND_MULTIPLE).apply {
            type = "video/mp4"
            clipData = clips
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            if (uris.size == 1) putExtra(Intent.EXTRA_STREAM, uris.first())
            else putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
        }
        val chooser = Intent.createChooser(send, "分享精華").apply {
            putExtra(Intent.EXTRA_EXCLUDE_COMPONENTS, arrayOf(ComponentName(context, MainActivity::class.java)))
        }
        return PreparedHighlightShare(chooser, directory)
    } catch (error: Exception) {
        directory.deleteRecursively()
        throw error
    }
}
