package me.momonong.highlightcraft

import java.io.File
import java.io.IOException
import java.io.InputStream
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.concurrent.TimeUnit
import kotlin.coroutines.resumeWithException
import kotlinx.coroutines.suspendCancellableCoroutine
import okhttp3.Call
import okhttp3.Callback
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.ResponseBody

internal const val VERIFIED_UPDATE_DIRECTORY = "highlightcraft-updates"

internal class UpdateClient(private val packageName: String) {
    private val endpoints = UpdateEndpoints(OFFICIAL_UPDATE_BASE)

    suspend fun check(): UpdateRelease? =
        get(endpoints.latest, "application/json", onMissing = { null }) { body ->
            val source = body.source()
            if (source.request(MAX_UPDATE_METADATA_BYTES + 1L)) {
                throw UpdateFailure("更新資訊超過大小限制。")
            }
            parseUpdateRelease(source.readByteArray(), packageName)
        }

    suspend fun download(release: UpdateRelease, store: UpdatePackageStore): VerifiedUpdate =
        get(
            endpoints.apk(release.versionCode),
            UPDATE_APK_MIME_TYPE,
            onMissing = { throw UpdateFailure("找不到更新檔，請重新檢查更新。") },
            onAbandoned = { update: VerifiedUpdate -> update.file.delete() },
        ) { body ->
            val length = body.contentLength()
            if (length >= 0 && length != release.sizeBytes) {
                throw UpdateFailure("更新檔案大小與發布資訊不符。")
            }
            store.save(body.byteStream(), release)
        }

    private suspend fun <T> get(
        url: String,
        accept: String,
        onMissing: () -> T,
        onAbandoned: (T) -> Unit = {},
        read: (ResponseBody) -> T,
    ): T = suspendCancellableCoroutine { continuation ->
        val request = Request.Builder().url(url)
            .header("Accept", accept)
            .header("Accept-Encoding", "identity")
            .header("Cache-Control", "no-cache, no-store")
            .build()
        val call = http.newCall(request)
        continuation.invokeOnCancellation { call.cancel() }
        call.enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                continuation.resumeWithException(e)
            }

            override fun onResponse(call: Call, response: Response) {
                val result = try {
                    response.use {
                        when (it.code) {
                            200 -> read(it.body)
                            404 -> onMissing()
                            in 300..399 -> throw UpdateFailure("更新服務回傳轉址，請確認伺服器網址。")
                            else -> throw UpdateFailure("更新服務目前無法使用（HTTP ${it.code}）。")
                        }
                    }
                } catch (failure: Exception) {
                    continuation.resumeWithException(failure)
                    return
                }
                continuation.resume(result) { _, abandoned, _ -> onAbandoned(abandoned) }
            }
        })
    }

    private companion object {
        val http = OkHttpClient.Builder()
            .connectTimeout(8, TimeUnit.SECONDS)
            .readTimeout(15, TimeUnit.SECONDS)
            .callTimeout(2, TimeUnit.MINUTES)
            .followRedirects(false)
            .followSslRedirects(false)
            .retryOnConnectionFailure(false)
            .build()
    }
}

internal class VerifiedUpdate(val release: UpdateRelease, val file: File) {
    fun verifyContents() {
        if (!file.isFile || file.length() != release.sizeBytes) {
            throw UpdateFailure("更新檔已遺失或不完整，請重新下載。")
        }
        file.inputStream().use { verifyUpdateBytes(it, release) }
    }
}

internal class UpdatePackageStore(
    cacheDir: File,
    private val verifyPackage: (File, UpdateRelease) -> Unit,
) {
    private val staging = File(cacheDir, "highlightcraft-update-staging")
    private val verified = File(cacheDir, VERIFIED_UPDATE_DIRECTORY)

    fun save(input: InputStream, release: UpdateRelease): VerifiedUpdate {
        Files.createDirectories(staging.toPath())
        val candidate = File.createTempFile("highlightcraft-update-", ".apk", staging)
        try {
            candidate.outputStream().buffered().use { verifyUpdateBytes(input, release, it) }
            verifyPackage(candidate, release)
            Files.createDirectories(verified.toPath())
            val ready = File(verified, candidate.name)
            Files.move(candidate.toPath(), ready.toPath(), StandardCopyOption.ATOMIC_MOVE)
            return VerifiedUpdate(release, ready)
        } finally {
            candidate.delete()
        }
    }

    fun existingVerifiedFile(name: String): File? {
        if (!name.matches(Regex("highlightcraft-update-[0-9]+\\.apk"))) return null
        return File(verified, name).takeIf(File::isFile)
    }

    fun removeExpired() {
        val expiry = System.currentTimeMillis() - TimeUnit.DAYS.toMillis(1)
        for (directory in listOf(staging, verified)) {
            directory.listFiles()?.filter { it.lastModified() < expiry }?.forEach(File::delete)
        }
    }

}
