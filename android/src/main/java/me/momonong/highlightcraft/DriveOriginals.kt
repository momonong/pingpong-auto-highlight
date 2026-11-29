package me.momonong.highlightcraft

import android.content.ClipData
import android.content.ClipDescription
import android.content.ContentProvider
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.database.Cursor
import android.database.MatrixCursor
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.provider.OpenableColumns
import android.webkit.MimeTypeMap
import java.io.File
import java.io.FileNotFoundException
import java.util.UUID

internal const val GOOGLE_DRIVE_PACKAGE = "com.google.android.apps.docs"
internal data class DriveOriginal(val id: String, val name: String, val bytes: Long)

/** Only these exact, read-only URIs are granted to the Drive activity on explicit user action. */
internal fun sendOriginalsToDrive(context: Context, originals: List<DriveOriginal>): Intent {
    require(originals.isNotEmpty())
    val uris = ArrayList(originals.map { original ->
        val uri = Uri.Builder().scheme("content").authority("${context.packageName}.originals")
            .appendPath(original.id).appendPath(original.name.replace(Regex("[/\\\\\\p{Cntrl}]"), "_").take(240))
            .build()
        val file = originalFile(context, uri)
        if (original.bytes <= 0 || file.length() != original.bytes)
            throw FileNotFoundException("這支影片的完整暫存已不存在，請從相簿重新選取。")
        uri
    })
    val clips = ClipData(ClipDescription("HighlightCraft", arrayOf("video/*")), ClipData.Item(uris.first()))
    uris.drop(1).forEach { clips.addItem(ClipData.Item(it)) }
    return Intent(if (uris.size == 1) Intent.ACTION_SEND else Intent.ACTION_SEND_MULTIPLE).apply {
        setPackage(GOOGLE_DRIVE_PACKAGE)
        type = "video/*"
        clipData = clips
        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        if (uris.size == 1) putExtra(Intent.EXTRA_STREAM, uris.first())
        else putParcelableArrayListExtra(Intent.EXTRA_STREAM, uris)
    }
}

private fun originalFile(context: Context, uri: Uri): File {
    val parts = uri.pathSegments
    if (uri.scheme != "content" || uri.authority != "${context.packageName}.originals" ||
        parts.size != 2 || parts[1].isBlank() ||
        runCatching { UUID.fromString(parts[0]).toString() }.getOrNull() != parts[0]
    ) throw FileNotFoundException("原片位置無效。")
    val root = File(context.noBackupFilesDir.canonicalFile, "intake")
    val source = root.resolve(parts[0]).resolve("source")
    if (source.canonicalFile != source || !source.isFile) throw FileNotFoundException("找不到原片。")
    return source
}

class OriginalVideoProvider : ContentProvider() {
    override fun onCreate() = true
    override fun getType(uri: Uri): String {
        val ext = uri.lastPathSegment.orEmpty().substringAfterLast('.', "").lowercase()
        return MimeTypeMap.getSingleton().getMimeTypeFromExtension(ext)?.takeIf { it.startsWith("video/") }
            ?: "video/*"
    }
    override fun query(uri: Uri, projection: Array<out String>?, selection: String?,
        selectionArgs: Array<out String>?, sortOrder: String?): Cursor {
        val source = originalFile(requireNotNull(context), uri)
        val fields = projection ?: arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE)
        return MatrixCursor(fields, 1).apply {
            addRow(fields.map { when (it) {
                OpenableColumns.DISPLAY_NAME -> uri.lastPathSegment
                OpenableColumns.SIZE -> source.length()
                else -> null
            } })
        }
    }
    override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor {
        if (mode != "r") throw SecurityException("原片只供讀取。")
        return ParcelFileDescriptor.open(originalFile(requireNotNull(context), uri), ParcelFileDescriptor.MODE_READ_ONLY)
    }
    override fun insert(uri: Uri, values: ContentValues?): Uri = throw UnsupportedOperationException()
    override fun delete(uri: Uri, selection: String?, selectionArgs: Array<out String>?): Int =
        throw UnsupportedOperationException()
    override fun update(uri: Uri, values: ContentValues?, selection: String?, selectionArgs: Array<out String>?): Int =
        throw UnsupportedOperationException()
}
