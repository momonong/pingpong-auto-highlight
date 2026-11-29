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

internal class PreparedHighlightShare(val file: File, val displayName: String, val chooser: Intent) {
    fun discard() { file.parentFile?.deleteRecursively() }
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
    download: (File) -> Unit,
): PreparedHighlightShare {
    require(selection.isNotEmpty() && selection.all { it.kind != HighlightKind.Other } &&
        (selection.size == 1 || selection.all { it.kind == HighlightKind.Point }) &&
        selection.distinctBy { it.filename }.size == selection.size) { "請選擇這場比賽的好球或整場精華。" }
    pruneHighlightShares(context.cacheDir)
    val directory = File(context.cacheDir, "shared-highlights/${UUID.randomUUID()}")
    check(directory.mkdirs()) { "無法建立分享影片的暫存空間。" }
    try {
        val match = matchName.substringBeforeLast('.', matchName).replace(Regex("""[/\\\p{Cntrl}]"""), "_")
            .trim().take(72).ifBlank { "桌球比賽" }
        val label = selection.singleOrNull()?.label ?: "自選精華（${selection.size} 球）"
        val displayName = "$match・$label.mp4"
        val file = File(directory, "highlight.mp4")
        download(file)
        check(file.isFile && file.length() > 0) { "影片尚未下載完成，請重試。" }
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.highlights", file, displayName)
        val send = Intent(Intent.ACTION_SEND).apply {
            type = "video/mp4"
            clipData = ClipData(ClipDescription(displayName, arrayOf("video/mp4")), ClipData.Item(uri))
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            putExtra(Intent.EXTRA_STREAM, uri)
        }
        val chooser = Intent.createChooser(send, "分享精華").apply {
            putExtra(Intent.EXTRA_EXCLUDE_COMPONENTS, arrayOf(ComponentName(context, MainActivity::class.java)))
        }
        return PreparedHighlightShare(file, displayName, chooser)
    } catch (error: Exception) {
        directory.deleteRecursively()
        throw error
    }
}
