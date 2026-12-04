package me.momonong.highlightcraft

import com.google.gson.Strictness
import com.google.gson.stream.JsonReader
import com.google.gson.stream.JsonToken
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.net.URI
import java.net.URISyntaxException
import java.security.MessageDigest

internal const val OFFICIAL_UPDATE_BASE = "https://momonong.me/pingpong"
internal const val MAX_UPDATE_METADATA_BYTES = 8 * 1024
internal const val MAX_UPDATE_APK_BYTES = 128L * 1024 * 1024
internal const val UPDATE_APK_MIME_TYPE = "application/vnd.android.package-archive"

internal open class UpdateFailure(message: String) : IOException(message)

internal class UpdateSignInRequired(message: String) : UpdateFailure(message)

internal class UpdateEndpoints(base: String) {
    private val directory: String

    init {
        val uri = try {
            URI(base)
        } catch (_: URISyntaxException) {
            null
        }
        if (uri?.scheme != "https" || uri.host == null || uri.rawUserInfo != null ||
            uri.rawQuery != null || uri.rawFragment != null || uri.port !in -1..65535 || uri.port == 0 ||
            !Regex("(?:/[A-Za-z0-9_-]+)*/?").matches(uri.rawPath.orEmpty())
        ) {
            throw UpdateFailure("請使用有效的 HTTPS 伺服器網址檢查更新。")
        }
        directory = uri.toASCIIString().removeSuffix("/") + "/static/mobile"
    }

    val latest get() = "$directory/latest.json"
    val latestV2 get() = "$directory/latest-v2.json"

    fun apk(versionCode: Int): String = "$directory/highlightcraft-$versionCode.apk"
}

internal data class UpdateRelease(
    val packageName: String,
    val versionCode: Int,
    val versionName: String,
    val sizeBytes: Long,
    val sha256: String,
    val releaseNotes: List<String> = emptyList(),
)

internal fun parseUpdateRelease(bytes: ByteArray, packageName: String): UpdateRelease {
    val invalid = UpdateFailure("更新資訊格式有誤，請稍後再試。")
    val fields = mutableMapOf<String, String>()
    val notes = mutableListOf<String>()
    try {
        JsonReader(bytes.decodeToString(throwOnInvalidSequence = true).reader()).use { reader ->
            reader.strictness = Strictness.STRICT
            reader.beginObject()
            while (reader.hasNext()) {
                val field = reader.nextName()
                if (field == "releaseNotes") {
                    if (notes.isNotEmpty() || reader.peek() != JsonToken.BEGIN_ARRAY) throw invalid
                    reader.beginArray()
                    while (reader.hasNext()) {
                        if (notes.size == 8 || reader.peek() != JsonToken.STRING) throw invalid
                        val note = reader.nextString()
                        if (!note.isUpdateDisplayText()) throw invalid
                        notes += note.trim()
                    }
                    reader.endArray()
                    if (notes.isEmpty()) throw invalid
                    continue
                }
                val token = when (field) {
                    "versionCode", "sizeBytes" -> JsonToken.NUMBER
                    "packageName", "versionName", "sha256" -> JsonToken.STRING
                    else -> throw invalid
                }
                if (field in fields || reader.peek() != token) throw invalid
                fields[field] = reader.nextString()
            }
            reader.endObject()
            if (reader.peek() != JsonToken.END_DOCUMENT) throw invalid
        }
    } catch (_: IOException) {
        throw invalid
    } catch (_: IllegalStateException) {
        throw invalid
    }

    if (fields["packageName"] != packageName) {
        throw UpdateFailure("發布資訊的套件名稱與此 App 不符。")
    }
    val versionCode = fields["versionCode"]?.toIntOrNull()?.takeIf { it > 0 } ?: throw invalid
    val versionName = fields["versionName"]?.takeIf { it.length <= 64 && it.isUpdateDisplayText() } ?: throw invalid
    val size = fields["sizeBytes"]?.toLongOrNull()?.takeIf { it in 1..MAX_UPDATE_APK_BYTES } ?: throw invalid
    val digest = fields["sha256"]?.takeIf { Regex("[0-9a-fA-F]{64}").matches(it) } ?: throw invalid
    return UpdateRelease(packageName, versionCode, versionName, size, digest.lowercase(), notes.toList())
}

private fun String.isUpdateDisplayText(): Boolean = isNotBlank() && codePoints().noneMatch {
    Character.isISOControl(it) || Character.getType(it) == Character.FORMAT.toInt() ||
        Character.getType(it) == Character.SURROGATE.toInt()
}

internal fun verifyUpdateBytes(
    input: InputStream,
    release: UpdateRelease,
    output: OutputStream? = null,
    onProgress: (Long) -> Unit = {},
) {
    if (release.sizeBytes !in 1..MAX_UPDATE_APK_BYTES) throw UpdateFailure("更新檔案大小超過限制。")
    val hash = MessageDigest.getInstance("SHA-256")
    val buffer = ByteArray(DEFAULT_BUFFER_SIZE)
    var size = 0L
    while (true) {
        val count = input.read(buffer)
        if (count == -1) break
        size += count
        if (size > release.sizeBytes) throw UpdateFailure("更新檔案大小與發布資訊不符。")
        hash.update(buffer, 0, count)
        output?.write(buffer, 0, count)
        onProgress(size)
    }
    if (size != release.sizeBytes) throw UpdateFailure("更新檔案大小與發布資訊不符。")
    if (hash.digest().updateHex() != release.sha256) throw UpdateFailure("更新檔案的 SHA-256 校驗失敗。")
}

internal fun ByteArray.updateHex(): String = joinToString("") { "%02x".format(it) }

internal data class UpdatePackageIdentity(
    val packageName: String,
    val versionCode: Long,
    val versionName: String?,
    val signers: Set<String>,
)

internal fun verifyUpdatePublisher(installed: UpdatePackageIdentity, apk: UpdatePackageIdentity) {
    if (apk.packageName != installed.packageName) {
        throw UpdateFailure("更新檔案與此 App 的套件名稱不符。")
    }
    if (installed.signers.isEmpty() || apk.signers != installed.signers)
        throw UpdateFailure("更新檔案與此 App 的簽章不符。")
}

internal fun verifyUpdatePackage(installed: UpdatePackageIdentity, apk: UpdatePackageIdentity, release: UpdateRelease) {
    verifyUpdatePublisher(installed, apk)
    if (apk.packageName != release.packageName) throw UpdateFailure("更新資訊的套件名稱與此 App 不符。")
    if (apk.versionCode <= installed.versionCode || apk.versionCode != release.versionCode.toLong() ||
        apk.versionName != release.versionName
    ) {
        throw UpdateFailure("更新檔案與發布版本不符，或未比目前版本新。")
    }
}
