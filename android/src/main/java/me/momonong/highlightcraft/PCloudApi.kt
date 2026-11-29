package me.momonong.highlightcraft

import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.io.File
import java.io.IOException
import java.io.InterruptedIOException
import java.io.RandomAccessFile
import java.nio.CharBuffer
import java.security.MessageDigest
import java.util.Locale
import java.util.UUID
import java.util.concurrent.TimeUnit
import okhttp3.Call
import okhttp3.ConnectionPool
import okhttp3.FormBody
import okhttp3.HttpUrl
import okhttp3.Interceptor
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Request
import okhttp3.RequestBody
import okio.Buffer
import okio.BufferedSink

enum class PCloudRegion(internal val locationId: Long, internal val host: String) {
    US(1, "api.pcloud.com"), EU(2, "eapi.pcloud.com"),
}

data class PCloudAccount(val region: PCloudRegion, val userId: Long, val email: String, val token: String) {
    val privateWebUrl: String get() = "https://my.pcloud.com/#page=filemanager"
    override fun toString() = "PCloudAccount(region=$region, userId=$userId)"
}

enum class PCloudTwoFactor { SMS, AUTHENTICATOR, UNKNOWN }
enum class PCloudCodeDelivery { SMS, DEVICE }

class PCloudChallenge internal constructor(
    val region: PCloudRegion,
    val type: PCloudTwoFactor,
    val hasDevices: Boolean,
    internal val email: String,
    internal val token: String,
)

sealed interface PCloudLogin {
    data class SignedIn(val account: PCloudAccount) : PCloudLogin
    data class TwoFactor(val challenge: PCloudChallenge) : PCloudLogin
}

data class PCloudUploadCheckpoint(
    val region: PCloudRegion,
    val userId: Long,
    val sourceId: String,
    val folderId: Long,
    val name: String,
    val size: Long,
    val sourceModifiedAt: Long,
    val sha256: String,
    val uploadId: Long?,
)

data class PCloudFile(
    val fileId: Long,
    val folderId: Long,
    val name: String,
    val size: Long,
    val privateFolderUrl: String,
)

class PCloudException(val resultCode: Int?, message: String) : IOException(message) {
    val isSessionExpired: Boolean get() = resultCode in setOf(1000, 2000, 2205, 2229)
}

class PCloudCancellation {
    @Volatile var cancelled: Boolean = false
        private set
    private var active: Call? = null

    @Synchronized fun cancel() {
        cancelled = true
        active?.cancel()
    }

    internal fun checkActive() {
        if (cancelled || Thread.currentThread().isInterrupted) throw InterruptedIOException("pCloud 作業已暫停。")
    }

    @Synchronized internal fun track(call: Call) {
        checkActive()
        active = call
    }

    @Synchronized internal fun untrack(call: Call) {
        if (active === call) active = null
    }
}

class PCloudApi private constructor(private val client: OkHttpClient) {
    constructor() : this(CLIENT)
    internal constructor(fixture: Interceptor) : this(CLIENT.newBuilder().addInterceptor(fixture).build())

    fun login(
        email: String,
        password: CharArray,
        cancellation: PCloudCancellation = PCloudCancellation(),
    ): PCloudLogin {
        val address = email.trim()
        return withSecret(password) { secret ->
            require(address.length in 3..254 && '@' in address && address.none(Char::isISOControl)) {
                "請輸入 pCloud 帳號的電子郵件。"
            }
            require(secret.isNotEmpty()) { "請輸入 pCloud 密碼。" }
            val body = form(AUTH_OPTIONS + ("username" to address), "password" to secret)
            var region = PCloudRegion.US
            var data = request(region, "userinfo", cancellation, body)
            if (data.result() == 2321) {
                val locationId = data.objectOrNull("location")?.number("id") ?: data.number("locationid")
                val target = PCloudRegion.entries.singleOrNull { it.locationId == locationId }
                if (target == null || target == region) throw PCloudException(2321, "無法確認 pCloud 帳號的資料區域。")
                region = target
                data = request(region, "userinfo", cancellation, body)
            }
            if (data.result() == 2297) {
                val challenge = PCloudChallenge(
                    region,
                    when (data.number("tfatype")) {
                        1L -> PCloudTwoFactor.SMS
                        2L -> PCloudTwoFactor.AUTHENTICATOR
                        else -> PCloudTwoFactor.UNKNOWN
                    },
                    data.flag("hasdevices") == true,
                    address,
                    data.token("token"),
                )
                PCloudLogin.TwoFactor(challenge)
            } else {
                if (data.result() == 2000) throw PCloudException(2000, "pCloud 帳號或密碼有誤。")
                PCloudLogin.SignedIn(account(region, address, data.checked()))
            }
        }
    }

    fun requestCode(
        challenge: PCloudChallenge,
        delivery: PCloudCodeDelivery,
        cancellation: PCloudCancellation = PCloudCancellation(),
    ) {
        val method = when (delivery) {
            PCloudCodeDelivery.SMS -> "tfa_sendcodeviasms"
            PCloudCodeDelivery.DEVICE -> "tfa_sendcodeviasysnotification"
        }
        request(challenge.region, method, cancellation, form(mapOf("token" to challenge.token))).checked()
    }

    fun verifyCode(
        challenge: PCloudChallenge,
        code: CharArray,
        recovery: Boolean = false,
        cancellation: PCloudCancellation = PCloudCancellation(),
    ): PCloudAccount = withSecret(code) { secret ->
        require(secret.isNotEmpty()) { "請輸入 pCloud 驗證碼。" }
        val method = if (recovery) "tfa_loginwithrecoverycode" else "tfa_login"
        val body = form(AUTH_OPTIONS + ("token" to challenge.token), "code" to secret)
        val result = request(challenge.region, method, cancellation, body)
        if (result.result() in setOf(2000, 2012, 2064, 2074, 2092)) {
            throw PCloudException(result.result(), "pCloud 驗證碼無效或驗證工作階段已過期。")
        }
        account(challenge.region, challenge.email, result.checked())
    }

    fun logout(account: PCloudAccount, cancellation: PCloudCancellation = PCloudCancellation()) {
        execute(account, "logout", cancellation)
    }

    fun verifySession(account: PCloudAccount, cancellation: PCloudCancellation = PCloudCancellation()): PCloudAccount {
        val details = execute(account, "userinfo", cancellation)
        if (details.positive("userid") != account.userId) {
            throw PCloudException(1000, "pCloud 登入帳號已變更，請重新登入。")
        }
        return account.copy(email = details.text("email") ?: account.email)
    }

    fun listOriginals(
        account: PCloudAccount,
        cancellation: PCloudCancellation = PCloudCancellation(),
    ): List<PCloudFile> {
        val parent = listFolder(account, "/$APP_FOLDER", cancellation) ?: return emptyList()
        val parentId = privateFolderId(parent, 0, APP_FOLDER)
        val originals = listFolder(account, "/$APP_FOLDER/$ORIGINALS_FOLDER", cancellation) ?: return emptyList()
        val folderId = privateFolderId(originals, parentId, ORIGINALS_FOLDER)
        val linked = publiclyLinkedFolders(account, cancellation)
        requirePrivate(setOf(0L, parentId, folderId), linked)
        val content = originals.get("contents")?.takeIf { it.isJsonArray }?.asJsonArray
            ?: throw formatError()
        return content.mapNotNull { item ->
            val file = item.takeIf { it.isJsonObject }?.asJsonObject ?: return@mapNotNull null
            if (file.flag("isfolder") != false || file.flag("ismine") != true || file.flag("isshared") == true ||
                (file.number("category") != 2L && file.text("contenttype")?.startsWith("video/") != true)
            ) return@mapNotNull null
            file.toFile(account, folderId)
        }
    }

    fun upload(
        account: PCloudAccount,
        source: File,
        filename: String,
        sourceId: String,
        checkpoint: PCloudUploadCheckpoint?,
        cancellation: PCloudCancellation,
        saveCheckpoint: (PCloudUploadCheckpoint) -> Unit,
        onProgress: (Long, Long) -> Unit,
    ): PCloudFile {
        require(runCatching { UUID.fromString(sourceId).toString() == sourceId }.getOrDefault(false)) {
            "原片的本機編號無效。"
        }
        val size = source.length()
        val modified = source.lastModified()
        if (!source.isFile || size <= 0) throw IOException("手機上的原片暫存已遺失或損壞。")
        if (checkpoint != null && (checkpoint.region != account.region || checkpoint.userId != account.userId ||
            checkpoint.sourceId != sourceId || checkpoint.size != size || checkpoint.sourceModifiedAt != modified)
        ) throw IOException("這筆上傳不屬於目前的 pCloud 帳號或原片。")

        val folderId = ensurePrivateFolders(account, cancellation)
        val name = cloudFilename(filename, sourceId)
        val checksums = calculate(source, size, cancellation)
        verifySource(source, size, modified)
        if (checkpoint != null && (checkpoint.folderId != folderId || checkpoint.name != name ||
            checkpoint.sha256 != checksums.sha256)
        ) throw IOException("pCloud 資料夾或暫存原片已變更。")

        var state = checkpoint ?: PCloudUploadCheckpoint(
            account.region, account.userId, sourceId, folderId, name, size, modified, checksums.sha256, null,
        ).also(saveCheckpoint)
        published(account, state, checksums, cancellation)?.let {
            onProgress(size, size)
            return it
        }

        var uploadId = state.uploadId
        var offset = 0L
        if (uploadId != null) {
            val remote = uploadInfo(account, uploadId, cancellation)
            if (remote == null) {
                uploadId = null
            } else {
                offset = remote.number("size")?.takeIf { it in 0L..size } ?: throw formatError()
                if (offset > 0L) {
                    val prefix = if (offset == size) checksums else calculate(source, offset, cancellation)
                    if (!remote.matches(prefix)) throw IOException("pCloud 上傳內容與手機原片不符，請核對這筆影片。")
                }
            }
        }
        if (uploadId == null) {
            uploadId = execute(account, "upload_create", cancellation, mapOf("filesize" to size.toString()))
                .positive("uploadid")
            state = state.copy(uploadId = uploadId)
            saveCheckpoint(state)
        }

        onProgress(offset, size)
        RandomAccessFile(source, "r").use { input ->
            input.seek(offset)
            val buffer = ByteArray(CHUNK_SIZE)
            while (offset < size) {
                cancellation.checkActive()
                val length = minOf(size - offset, buffer.size.toLong()).toInt()
                input.readFully(buffer, 0, length)
                request(
                    account.region, "upload_write", cancellation, ChunkBody(buffer, length), account.token,
                    mapOf("uploadid" to uploadId.toString(), "uploadoffset" to offset.toString()),
                ).checked()
                offset += length
                onProgress(offset, size)
            }
        }

        verifySource(source, size, modified)
        val staged = uploadInfo(account, uploadId, cancellation)
        if (staged?.number("size") != size || !staged.matches(checksums)) {
            throw IOException("pCloud 尚未確認完整原片的長度與校驗值。")
        }
        if (ensurePrivateFolders(account, cancellation) != folderId) {
            throw IOException("pCloud 目的地已變更，請核對資料夾。")
        }

        val saved = try {
            execute(account, "upload_save", cancellation, mapOf(
                "uploadid" to uploadId.toString(), "folderid" to folderId.toString(),
                "name" to name, "ifhash" to "new",
            )).requiredObject("metadata").toFile(account, folderId)
        } catch (error: IOException) {
            cancellation.checkActive()
            published(account, state, checksums, cancellation)?.let { return it }
            throw error
        }
        if (saved.name != name || saved.size != size) {
            throw IOException("pCloud 回報檔名衝突或原片長度不符，請先查看資料夾。")
        }
        val verified = published(account, state, checksums, cancellation)
        if (verified?.fileId != saved.fileId) throw IOException("pCloud 已回應存檔，仍需確認原片。")
        return verified
    }

    private fun uploadInfo(account: PCloudAccount, id: Long, cancel: PCloudCancellation): JsonObject? {
        val outcome = request(account.region, "upload_info", cancel, form(mapOf("uploadid" to id.toString())), account.token)
        if (outcome.result() in setOf(1900, 2009)) return null
        val detail = outcome.text("error")?.trimEnd('.')?.lowercase(Locale.ROOT)
        if (outcome.result() in 2000..2999 && detail in setOf("upload not found", "upload does not exist", "no such upload")) {
            return null
        }
        return outcome.checked()
    }

    private fun published(
        account: PCloudAccount,
        state: PCloudUploadCheckpoint,
        checksums: Checksums,
        cancel: PCloudCancellation,
    ): PCloudFile? {
        val path = "/$APP_FOLDER/$ORIGINALS_FOLDER/${state.name}"
        val data = request(account.region, "checksumfile", cancel, form(mapOf("path" to path)), account.token)
        if (data.result() in setOf(2002, 2009)) return null

        val file = data.checked().requiredObject("metadata").toFile(account, state.folderId)
        if (file.size != state.size || file.name != state.name || !data.matches(checksums)) {
            throw IOException("pCloud 有同名但內容不同的影片，原有影片已保留。請核對目的資料夾。")
        }
        return file
    }

    private fun ensurePrivateFolders(account: PCloudAccount, cancel: PCloudCancellation): Long {
        fun child(parent: Long, name: String): Long {
            val result = execute(account, "createfolderifnotexists", cancel, mapOf("folderid" to parent.toString(), "name" to name))
            return privateFolderId(result.requiredObject("metadata"), parent, name)
        }
        val linked = publiclyLinkedFolders(account, cancel)
        requirePrivate(setOf(0L), linked)
        val parent = child(0, APP_FOLDER)
        requirePrivate(setOf(parent), linked)
        val folder = child(parent, ORIGINALS_FOLDER)
        requirePrivate(setOf(folder), linked)
        return folder
    }

    private fun listFolder(account: PCloudAccount, path: String, cancel: PCloudCancellation): JsonObject? {
        val reply = request(account.region, "listfolder", cancel, form(mapOf("path" to path)), account.token)
        if (reply.result() in setOf(2002, 2005, 2009)) return null
        return reply.checked().requiredObject("metadata")
    }

    private fun privateFolderId(info: JsonObject, parent: Long, name: String): Long {
        if (info.flag("isfolder") != true || info.flag("ismine") != true || info.flag("isshared") != false ||
            info.flag("ispublicroot") == true || info.flag("encrypted") == true ||
            info.number("parentfolderid") != parent || info.text("name") != name
        ) throw IOException("pCloud 目的地不是本人持有的私有資料夾。請在官方檔案管理員確認。")
        return info.positive("folderid")
    }

    private fun publiclyLinkedFolders(account: PCloudAccount, cancel: PCloudCancellation): Set<Long> {
        val response = execute(account, "listpublinks", cancel)
        val links = response.get("publinks")?.takeIf { it.isJsonArray }?.asJsonArray ?: throw formatError()
        return links.mapNotNull { link ->
            link.takeIf { it.isJsonObject }?.asJsonObject?.objectOrNull("metadata")?.number("folderid")
        }.toSet()
    }

    private fun requirePrivate(folders: Set<Long>, linked: Set<Long>) {
        if (folders.any(linked::contains)) {
            throw IOException("pCloud 目的資料夾或它的上層已有公開連結。請先在 pCloud 移除該連結。")
        }
    }

    private fun execute(
        account: PCloudAccount,
        method: String,
        cancel: PCloudCancellation,
        parameters: Map<String, String> = emptyMap(),
    ) = request(account.region, method, cancel, form(parameters), account.token).checked()

    private fun request(
        region: PCloudRegion,
        method: String,
        cancel: PCloudCancellation,
        body: RequestBody,
        token: String? = null,
        uploadParameters: Map<String, String> = emptyMap(),
    ): JsonObject {
        val url = HttpUrl.Builder().scheme("https").host(region.host).addPathSegment(method)
        uploadParameters.forEach { (key, value) -> url.addQueryParameter(key, value) }
        val builder = Request.Builder().url(url.build())
            .method(if (uploadParameters.isEmpty()) "POST" else "PUT", body)
            .header("Accept", "application/json")
            .header("Cache-Control", "no-store")
            .header("Connection", "close")
            .header("User-Agent", "HighlightCraft Android")
        if (token != null) {
            if (!TOKEN.matches(token)) throw PCloudException(1000, "手機上的 pCloud 登入資料無效，請重新登入。")
            builder.header("Cookie", "auth=$token")
        }
        val call = client.newCall(builder.build())
        cancel.track(call)
        try {
            return call.execute().use { response ->
                if (!response.isSuccessful) {
                    val code = if (response.code == 401) 1000 else null
                    throw PCloudException(code, "pCloud 服務回傳 HTTP ${response.code}。")
                }
                val content = response.body.source()
                if (content.request(MAX_DESCRIPTION + 1)) throw formatError()
                try {
                    JsonParser.parseString(content.readUtf8()).asJsonObject
                } catch (_: RuntimeException) {
                    throw formatError()
                }
            }
        } finally {
            cancel.untrack(call)
        }
    }

    private fun account(region: PCloudRegion, fallbackAddress: String, data: JsonObject): PCloudAccount =
        PCloudAccount(region, data.positive("userid"), data.text("email") ?: fallbackAddress, data.token("auth"))

    private fun JsonObject.toFile(account: PCloudAccount, folder: Long): PCloudFile {
        if (flag("isfolder") != false || flag("ismine") != true || flag("isshared") == true ||
            number("parentfolderid") != folder
        ) throw IOException("pCloud 回傳了目的資料夾之外或已分享的檔案。")
        val fileName = text("name") ?: throw formatError()
        return PCloudFile(positive("fileid"), folder, fileName, positive("size"),
            account.privateWebUrl + "&folder=$folder")
    }

    private fun JsonObject.checked(): JsonObject {
        val code = result()
        if (code == 0) return this
        val message = when (code) {
            1000, 2000, 2205, 2229 -> "pCloud 登入已過期，請重新登入。"
            2003 -> "pCloud 拒絕存取此資料夾或影片。"
            2008 -> "pCloud 儲存配額不足。"
            2306 -> "請先到 pCloud 官方網站完成帳號驗證。"
            2321 -> "無法確認 pCloud 帳號的資料區域。"
            4000 -> "pCloud 暫時限制請求次數，請稍後再試。"
            else -> "pCloud 作業未完成（$code）。請確認連線與雲端資料夾後重試。"
        }
        throw PCloudException(code, message)
    }

    private fun JsonObject.result(): Int =
        number("result")?.takeIf { it in 0L..9999L }?.toInt() ?: throw formatError()
    private fun JsonObject.number(key: String) =
        get(key)?.takeIf { it.isJsonPrimitive }?.asString?.toLongOrNull()
    private fun JsonObject.positive(key: String) = number(key)?.takeIf { it > 0 } ?: throw formatError()
    private fun JsonObject.flag(key: String) =
        get(key)?.takeIf { it.isJsonPrimitive && it.asJsonPrimitive.isBoolean }?.asBoolean
    private fun JsonObject.text(key: String) =
        get(key)?.takeIf { it.isJsonPrimitive && it.asJsonPrimitive.isString }?.asString?.takeIf { it.isNotBlank() }
    private fun JsonObject.token(key: String) = text(key)?.takeIf(TOKEN::matches) ?: throw formatError()
    private fun JsonObject.objectOrNull(key: String) = get(key)?.takeIf { it.isJsonObject }?.asJsonObject
    private fun JsonObject.requiredObject(key: String) = objectOrNull(key) ?: throw formatError()

    private fun JsonObject.matches(checksums: Checksums): Boolean {
        val sha256 = text("sha256")
        val sha1 = text("sha1")
        return when {
            sha256 != null -> sha256.equals(checksums.sha256, ignoreCase = true)
            sha1 != null -> sha1.equals(checksums.sha1, ignoreCase = true)
            else -> false
        }
    }

    private fun formatError() = PCloudException(null, "pCloud 回覆格式無法驗證。")

    private data class Checksums(val sha1: String, val sha256: String)

    private fun calculate(file: File, bytes: Long, cancel: PCloudCancellation): Checksums {
        val sha1 = MessageDigest.getInstance("SHA-1")
        val sha256 = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(512 * 1024)
            var remaining = bytes
            while (remaining > 0) {
                cancel.checkActive()
                val count = input.read(buffer, 0, minOf(remaining, buffer.size.toLong()).toInt())
                if (count <= 0) throw IOException("手機上的暫存原片已變更。")
                sha1.update(buffer, 0, count)
                sha256.update(buffer, 0, count)
                remaining -= count
            }
        }
        return Checksums(sha1.digest().hex(), sha256.digest().hex())
    }

    private fun ByteArray.hex() = joinToString("") { "%02x".format(Locale.ROOT, it) }

    private fun verifySource(file: File, size: Long, timestamp: Long) {
        if (!file.isFile || file.length() != size || file.lastModified() != timestamp) {
            throw IOException("手機上的暫存原片已變更。")
        }
    }

    private fun cloudFilename(original: String, sourceId: String): String {
        val clean = original.substringAfterLast('/').substringAfterLast('\\')
        val suffix = clean.substringAfterLast('.', "").takeIf { it.matches(Regex("[A-Za-z0-9]{1,6}")) }
        val last = if (suffix == null) clean else clean.removeSuffix(".$suffix")
        val stem = last.replace(UNSAFE_FILENAME, "_").trim(' ', '.').take(52)
            .dropLastWhile { Character.isHighSurrogate(it) }.ifBlank { "影片" }
        return "$stem ($sourceId)" + if (suffix == null) "" else ".$suffix"
    }

    private class ChunkBody(private val bytes: ByteArray, private val count: Int) : RequestBody() {
        override fun contentType() = "application/octet-stream".toMediaType()
        override fun contentLength() = count.toLong()
        override fun isOneShot() = true
        override fun writeTo(sink: BufferedSink) { sink.write(bytes, 0, count) }
    }

    private fun form(fields: Map<String, String>, secret: Pair<String, ByteArray>? = null): RequestBody {
        val normal = FormBody.Builder().apply { fields.forEach { (name, value) -> add(name, value) } }.build()
        val metadata = Buffer().also(normal::writeTo).readByteArray()
        val prefix = secret?.let { "&${it.first}=".encodeToByteArray() } ?: ByteArray(0)
        return object : RequestBody() {
            override fun contentType() = normal.contentType()
            override fun contentLength() = metadata.size.toLong() + prefix.size + 3L * (secret?.second?.size ?: 0)
            override fun isOneShot() = true
            override fun writeTo(sink: BufferedSink) {
                sink.write(metadata)
                sink.write(prefix)
                secret?.second?.forEach {
                    val value = it.toInt() and 255
                    sink.writeByte('%'.code).writeByte(HEX[value ushr 4].code).writeByte(HEX[value and 15].code)
                }
            }
        }
    }

    private inline fun <T> withSecret(original: CharArray, block: (ByteArray) -> T): T {
        try {
            require(original.size <= 1024) { "輸入的 pCloud 登入資料過長。" }
            val encoded = Charsets.UTF_8.encode(CharBuffer.wrap(original))
            val copied = ByteArray(encoded.remaining())
            try {
                encoded.get(copied)
                return block(copied)
            } finally {
                copied.fill(0)
                if (encoded.hasArray()) encoded.array().fill(0)
            }
        } finally {
            original.fill('\u0000')
        }
    }

    private companion object {
        const val APP_FOLDER = "HighlightCraft"
        const val ORIGINALS_FOLDER = "原始影片"
        const val CHUNK_SIZE = 4 * 1024 * 1024
        const val MAX_DESCRIPTION = 8 * 1024 * 1024L
        const val HEX = "0123456789ABCDEF"
        val TOKEN = Regex("[A-Za-z0-9+/_=.-]{1,128}")
        val UNSAFE_FILENAME = Regex("""[/:*?"<>|\p{Cntrl}]""")
        val AUTH_OPTIONS = mapOf("getauth" to "1", "device" to "HighlightCraft Android")
        val CLIENT: OkHttpClient = OkHttpClient.Builder()
            .followRedirects(false)
            .followSslRedirects(false)
            .retryOnConnectionFailure(false)
            .protocols(listOf(Protocol.HTTP_1_1))
            .connectionPool(ConnectionPool(0, 1, TimeUnit.MINUTES))
            .connectTimeout(15, TimeUnit.SECONDS)
            .readTimeout(90, TimeUnit.SECONDS)
            .writeTimeout(90, TimeUnit.SECONDS)
            .build()
    }
}
