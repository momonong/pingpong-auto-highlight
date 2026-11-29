package me.momonong.highlightcraft

import android.content.Intent
import android.net.Uri
import android.os.BadParcelableException
import android.os.Parcelable
import java.util.UUID

data class IntakeSource(val id: String, val uri: Uri)

object IntakeIntents {
    fun newRequestId(): String = UUID.randomUUID().toString()

    /** Launch with StartActivityForResult and read the successful result's data URI. */
    fun openVideo(): Intent = Intent(Intent.ACTION_OPEN_DOCUMENT)
        .addCategory(Intent.CATEGORY_OPENABLE)
        .setType("video/*")
        .putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)

    /** Use the same locally generated request ID when Activity creation replays a share. */
    @Suppress("DEPRECATION")
    fun fromShare(intent: Intent, requestId: String): List<IntakeSource> {
        if (intent.action != Intent.ACTION_SEND && intent.action != Intent.ACTION_SEND_MULTIPLE) return emptyList()
        if (intent.flags and Intent.FLAG_GRANT_READ_URI_PERMISSION == 0) return emptyList()

        val extra = try {
            when (intent.action) {
                Intent.ACTION_SEND -> listOfNotNull(intent.getParcelableExtra<Parcelable>(Intent.EXTRA_STREAM) as? Uri)
                else -> intent.getParcelableArrayListExtra<Parcelable>(Intent.EXTRA_STREAM).orEmpty().filterIsInstance<Uri>()
            }
        } catch (_: BadParcelableException) {
            emptyList()
        } catch (_: ClassCastException) {
            emptyList()
        }
        val uris = extra.ifEmpty {
            val clip = intent.clipData ?: return emptyList()
            (0 until clip.itemCount).mapNotNull { index -> clip.getItemAt(index).uri }
        }
        val selected = if (intent.action == Intent.ACTION_SEND) uris.take(1) else uris.distinct()
        return selected.mapIndexed { index, uri ->
            val id = UUID.nameUUIDFromBytes("$requestId\n$index\n$uri".toByteArray(Charsets.UTF_8)).toString()
            IntakeSource(id, uri)
        }
    }
}
