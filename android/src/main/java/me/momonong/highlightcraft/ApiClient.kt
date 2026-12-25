package me.momonong.highlightcraft

import com.google.gson.JsonArray
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest
import java.time.DateTimeException
import java.time.LocalDate
import java.time.LocalTime
import java.time.format.DateTimeFormatter
import java.util.Base64
import java.util.Locale
import java.util.concurrent.TimeUnit
import okhttp3.Call
import okhttp3.ConnectionPool
import okhttp3.Cookie
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import okio.BufferedSink

data class CraftJob(
    val id: String,
    val filename: String,
    val status: String,
    val progress: Double,
    val stage: String?,
    val error: String?,
    val videos: List<HighlightVideo> = emptyList(),
    val uploadId: String? = null,
    val driveArchive: CraftDriveArchive? = null,
    val technical: MatchTechnicalData? = null,
    val recordingDate: String? = null,
    val recordingTime: String? = null,
    val displayTitle: String? = null,
    val mediaRevision: String? = null,
    val candidateCount: Int? = null,
    val renderedRevision: Int? = null,
) {
    val previewFilename: String? get() = videos.firstOrNull()?.filename
}

enum class HighlightKind { Reel, Point, Other }

data class HighlightVideo(
    val filename: String,
    val kind: HighlightKind,
    val number: Int? = null,
    val start: Double? = null,
    val end: Double? = null,
    val rallyStart: Double? = null,
    val rallyEnd: Double? = null,
    val score: Double? = null,
    val preContextSeconds: Double? = null,
    val postContextSeconds: Double? = null,
) {
    val label: String get() = when (kind) {
        HighlightKind.Reel -> "整場精華"
        HighlightKind.Point -> if (number != null) "第 $number 球" else "單球精華"
        HighlightKind.Other -> "剪輯"
    }
}

enum class CraftArchiveStatus(val label: String) {
    Queued("等待歸檔"), Archiving("歸檔中"), Archived("已歸檔"), Failed("歸檔失敗");

    val isWorking: Boolean get() = this == Queued || this == Archiving
}

data class CraftDriveArchive(
    val status: CraftArchiveStatus,
    val fileId: String?,
    val filename: String? = null,
    val viewUrl: String? = fileId?.takeIf(DRIVE_FILE_ID::matches)?.let(::driveFileUrl),
)

data class MatchTechnicalData(
    val algorithm: String? = null,
    val sourceSeconds: Double? = null,
    val reelSeconds: Double? = null,
    val pointCount: Int? = null,
    val width: Int? = null,
    val height: Int? = null,
    val framesPerSecond: Double? = null,
)

private val DRIVE_FILE_ID = Regex("[A-Za-z0-9_-]{10,128}")

private fun driveFileUrl(id: String) = "https://drive.google.com/file/d/$id/view"

private fun JsonObject.objectField(key: String): JsonObject? =
    get(key)?.takeIf { it.isJsonObject }?.asJsonObject

private fun JsonObject.stringField(key: String): String? =
    get(key)?.takeIf { it.isJsonPrimitive && it.asJsonPrimitive.isString }?.asString
        ?.takeIf { it.isNotBlank() && it.none(Char::isISOControl) }

private fun JsonObject.nonnegativeNumber(key: String): Double? =
    get(key)?.takeIf { it.isJsonPrimitive && it.asJsonPrimitive.isNumber }?.asDouble
        ?.takeIf { it.isFinite() && it >= 0 }

private fun JsonObject.nonnegativeInt(key: String): Int? =
    get(key)?.takeIf { it.isJsonPrimitive && it.asJsonPrimitive.isNumber }?.asString?.toIntOrNull()
        ?.takeIf { it >= 0 }

internal data class SourceDisplay(val date: String?, val time: String?, val title: String?)

private val VIDEO_SUFFIX = Regex("""\.(mp4|mov|m4v|mkv|avi|webm|hevc)$""", RegexOption.IGNORE_CASE)
private val PIXEL_VIDEO = Regex(
    """PXL_([0-9]{8})_([0-9]{6})(?:[0-9]{3})?(?:[._~][A-Za-z0-9._~-]+)?""", RegexOption.IGNORE_CASE
)
private val MACHINE_NAME = Regex(
    """[0-9a-f]{24,128}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}|""" +
        """(?:source|upload|video|original)[_-][0-9a-f]{8,128}|""" +
        """(?:point|highlight|clip)_\d+(?:_rank_\d+)?|(?:best|selected)_points_reel""",
    RegexOption.IGNORE_CASE,
)
private val CAMERA_DAY = Regex("[0-9]{4}-[0-9]{2}-[0-9]{2}")
private val CLOCK = DateTimeFormatter.ofPattern("HH:mm:ss", Locale.ROOT)

private fun sourceStem(name: String?): String = name.orEmpty().replace('\\', '/')
    .substringAfterLast('/').trim().replace(VIDEO_SUFFIX, "")

private fun friendlySourceTitle(name: String?): String? = sourceStem(name).takeIf {
    it.isNotBlank() && it.none(Char::isISOControl) && !it.startsWith("PXL_", ignoreCase = true) &&
        !MACHINE_NAME.matches(it)
}

private fun captureDay(value: String?): String? {
    if (value == null || !CAMERA_DAY.matches(value) || value.startsWith("0000")) return null
    return try { LocalDate.parse(value).toString() } catch (_: DateTimeException) { null }
}

private fun captureTime(value: String?): String? = try {
    value?.let { LocalTime.parse(it).format(CLOCK) }
} catch (_: DateTimeException) { null }

private fun recordedAt(value: String?): Pair<String?, String?> {
    if (value == null) return null to null
    captureDay(value)?.let { return it to null }
    return try {
        val parsed = DateTimeFormatter.ISO_DATE_TIME.parse(value.replace(' ', 'T'))
        captureDay(LocalDate.from(parsed).toString())?.let { it to LocalTime.from(parsed).format(CLOCK) }
            ?: (null to null)
    } catch (_: DateTimeException) { null to null }
}

internal fun pixelCapture(name: String?): Pair<String?, String?> {
    val match = PIXEL_VIDEO.matchEntire(sourceStem(name)) ?: return null to null
    val (day, time) = match.destructured
    val date = captureDay("${day.take(4)}-${day.substring(4, 6)}-${day.takeLast(2)}")
    val clock = captureTime("${time.take(2)}:${time.substring(2, 4)}:${time.takeLast(2)}")
    return if (date != null && clock != null) date to clock else null to null
}

internal fun parseSourceDisplay(item: JsonObject): SourceDisplay {
    val result = item.objectField("result")
    val media = result?.objectField("media")
    val names = listOf(item.stringField("source_name"), item.stringField("filename"),
        result?.stringField("source_name"))
    val captures = listOf(recordedAt(result?.stringField("recorded_at")),
        recordedAt(media?.stringField("recorded_at"))) + names.map(::pixelCapture)
    val date = listOf(item.stringField("recording_date"), result?.stringField("recording_date"),
        media?.stringField("recording_date")).firstNotNullOfOrNull(::captureDay)
        ?: captures.firstNotNullOfOrNull { it.first }
    val time = captureTime(item.stringField("recording_time"))?.takeIf { date != null }
        ?: captures.firstNotNullOfOrNull { (day, clock) -> clock.takeIf { day == date } }
    val title = (listOf(item.stringField("display_title"), result?.stringField("display_title")) + names)
        .firstNotNullOfOrNull(::friendlySourceTitle)
    return SourceDisplay(date, time, title)
}

internal fun parseCraftDriveArchive(archive: JsonObject): CraftDriveArchive? {
    val status = when (archive.stringField("status")) {
        "queued" -> CraftArchiveStatus.Queued
        "archiving" -> CraftArchiveStatus.Archiving
        "archived" -> CraftArchiveStatus.Archived
        "failed" -> CraftArchiveStatus.Failed
        else -> return null
    }
    if (status != CraftArchiveStatus.Archived) return CraftDriveArchive(status, null)
    val id = archive.stringField("drive_file_id")?.takeIf(DRIVE_FILE_ID::matches)
    val expectedUrl = id?.let(::driveFileUrl)
    val url = archive.stringField("web_view_link")?.takeIf { it == expectedUrl } ?: expectedUrl
    return CraftDriveArchive(status, id, archive.stringField("filename")?.take(255), url)
}

internal fun parseMatchTechnicalData(result: JsonObject): MatchTechnicalData? {
    val media = result.objectField("media")
    val summary = result.objectField("summary")
    val editing = result.objectField("editing")
    val data = MatchTechnicalData(
        algorithm = result.stringField("algorithm_version")?.take(128),
        sourceSeconds = media?.nonnegativeNumber("duration"),
        reelSeconds = summary?.nonnegativeNumber("reel_duration"),
        pointCount = summary?.nonnegativeInt("point_count"),
        width = editing?.nonnegativeInt("width")?.takeIf { it > 0 },
        height = editing?.nonnegativeInt("height")?.takeIf { it > 0 },
        framesPerSecond = editing?.nonnegativeNumber("fps")?.takeIf { it > 0 },
    )
    return data.takeUnless { it == MatchTechnicalData() }
}

internal fun readJobPages(count: Int, fetch: (Int) -> CraftApi.JobsPage): CraftApi.JobsPage {
    require(count > 0)
    val records = linkedMapOf<String, CraftJob>()
    var next: Int? = 0
    for (pageNumber in 1..count) {
        val offset = next ?: break
        val page = fetch(offset)
        page.jobs.forEach { records[it.id] = it }
        next = page.nextOffset
    }
    return CraftApi.JobsPage(records.values.toList(), next)
}

data class CraftImport(
    val id: String,
    val filename: String?,
    val status: String,
    val error: String?,
    val size: Long?,
    val offset: Long,
)

class CraftApiException(val statusCode: Int, message: String) : IOException(message)

class CraftApi(startingBase: String = DEFAULT_BASE, allowLoopbackHttp: Boolean = false) {
    private val workspace = ApiWorkspace(startingBase, allowLoopbackHttp)
    val base: String get() = workspace.base

    fun login(username: String, password: String): CraftSession {
        require(username.isNotBlank() && password.isNotEmpty()) { "請輸入帳號和密碼。" }
        val input = JsonObject().apply {
            addProperty("username", username.trim())
            addProperty("password", password)
        }
        val session = request("/api/auth/login", 200, method = "POST", body = input.jsonBody()) { response ->
            val login = response.payload()
            val cookie = loginCookie(response)
            sessionFrom(login, cookie.name, cookie.value, cookie.expiresAt)
        }
        return me(session)
    }

    internal fun beginPhone(
        publicKey: String, linked: Boolean, existing: CraftSession?,
    ): PhoneChallenge {
        val input = JsonObject().apply {
            addProperty("public_key", publicKey)
            addProperty("mode", when {
                linked -> "login"
                existing != null -> "upgrade"
                else -> "link"
            })
        }
        return request("/api/auth/phone/start", 200, "POST", existing, body = input.jsonBody(), client = PHONE_CLIENT) {
            val data = it.payload()
            PhoneChallenge(data.requiredText("challenge"), data.text("approval"))
        }
    }

    internal fun finishPhone(challenge: PhoneChallenge, signature: String): CraftSession {
        val input = JsonObject().apply {
            addProperty("challenge", challenge.nonce)
            addProperty("signature", signature)
        }
        val session = request("/api/auth/phone/finish", 200, "POST", body = input.jsonBody(), client = PHONE_CLIENT) {
            val cookie = loginCookie(it)
            sessionFrom(it.payload(), cookie.name, cookie.value, cookie.expiresAt)
        }
        return verifiedSession(session, PHONE_CLIENT)
    }

    fun me(session: CraftSession): CraftSession = verifiedSession(session, CLIENT)

    private fun verifiedSession(session: CraftSession, client: OkHttpClient): CraftSession =
        request("/api/auth/me", 200, session = session, client = client) { response ->
            val verified = sessionFrom(
                response.payload(), session.cookieName, session.cookieValue, session.expiresAt,
            )
            if (verified.userId != session.userId) {
                throw IOException("登入帳號與伺服器回傳的身分不符。")
            }
            verified
        }

    fun logout(session: CraftSession) {
        request("/api/auth/logout", 204, method = "POST", session = session, body = EMPTY_BODY) {}
    }

    fun driveArchiveEnabled(session: CraftSession): Boolean =
        request("/api/config", 200, session = session) { response ->
            val flag = response.payload().get("drive_archive_enabled")
            flag?.isJsonPrimitive == true && flag.asJsonPrimitive.isBoolean && flag.asBoolean
        }

    fun retryArchive(session: CraftSession, uploadId: String) {
        request("${uploadPath(uploadId)}/drive-archive/retry", 202, "POST", session, body = EMPTY_BODY) {}
    }

    fun recentJobs(session: CraftSession, limit: Int = 30): List<CraftJob> {
        return jobsPage(session, limit).jobs
    }

    internal data class JobsPage(val jobs: List<CraftJob>, val nextOffset: Int?)

    internal fun jobsPage(session: CraftSession, limit: Int = 30, offset: Int = 0): JobsPage {
        require(limit in 1..100 && offset >= 0)
        return request("/api/jobs?scope=mine&limit=$limit&offset=$offset", 200, session = session) { response ->
            val payload = response.payload()
            val rows = payload.items("jobs")
            val jobs = rows.mapNotNull { item ->
                if (item.text("user_id") != session.userId) return@mapNotNull null
                val progress = item.get("progress")?.takeIf { it.isJsonPrimitive && it.asJsonPrimitive.isNumber }
                    ?.asDouble?.takeIf { it.isFinite() } ?: 0.0
                val display = parseSourceDisplay(item)
                CraftJob(
                    id = item.id("id"),
                    filename = item.text("filename") ?: "影片",
                    status = item.requiredText("status"),
                    progress = progress,
                    stage = item.text("stage"),
                    error = item.text("error"),
                    videos = item.videos(),
                    uploadId = item.text("upload_id")?.takeIf(API_ENTITY_ID::matches),
                    driveArchive = item.objectField("drive_archive")?.let(::parseCraftDriveArchive),
                    technical = item.objectField("result")?.let(::parseMatchTechnicalData),
                    recordingDate = display.date,
                    recordingTime = display.time,
                    displayTitle = display.title,
                    mediaRevision = item.stringField("updated_at"),
                    candidateCount = item.nonnegativeInt("candidate_count"),
                    renderedRevision = item.objectField("result")?.nonnegativeInt("cut_revision"),
                )
            }
            val end = offset + rows.size
            val total = payload.get("total")?.takeIf { it.isJsonPrimitive && it.asJsonPrimitive.isNumber }?.asLong
            JobsPage(jobs, end.takeIf { rows.isNotEmpty() && (total?.let { end < it } ?: (rows.size == limit)) })
        }
    }

    internal fun downloadPreview(
        session: CraftSession,
        jobId: String,
        filename: String,
        destination: File,
        cancellation: ApiCancellation? = null,
        onProgress: (Long, Long?) -> Unit = { _, _ -> },
    ) = downloadHighlights(session, jobId, listOf(filename), destination, cancellation, onProgress)

    /** Read one bounded block from a video already listed for this account. Never accept a full 200. */
    internal fun thumbnailBlock(
        session: CraftSession, jobId: String, filename: String, start: Long,
        etag: String?, cancellation: ApiCancellation,
    ): ThumbnailBlock {
        require(API_ENTITY_ID.matches(jobId) && PREVIEW_NAME.matches(filename))
        require(start in 0L..(Long.MAX_VALUE - THUMBNAIL_BLOCK_BYTES))
        val end = start + THUMBNAIL_BLOCK_BYTES - 1
        val headers = buildMap {
            put("Accept", "video/mp4")
            put("Accept-Encoding", "identity")
            put("Range", "bytes=$start-$end")
            if (etag != null) put("If-Range", etag)
        }
        return request("/api/jobs/$jobId/files/$filename", 206, session = session, headers = headers,
            cancellation = cancellation, client = THUMBNAIL_CLIENT) { response ->
            val range = response.header("Content-Range").orEmpty()
            val size = range.substringAfterLast('/').toLongOrNull() ?: throw IOException("缺少影片長度。")
            if (size <= start) throw IOException("影片長度不符。")
            val last = minOf(end, size - 1)
            val bytes = last - start + 1
            val version = response.header("ETag")
            if (range != "bytes $start-$last/$size" ||
                response.body.contentLength() != bytes || response.body.contentType()?.type != "video" ||
                (etag != null && etag != version)) {
                throw IOException("影片預覽範圍不符。")
            }
            ThumbnailBlock(response.body.source().readByteArray(bytes), size, version)
        }
    }

    internal fun downloadHighlights(
        session: CraftSession,
        jobId: String,
        filenames: List<String>,
        destination: File,
        cancellation: ApiCancellation? = null,
        onProgress: (Long, Long?) -> Unit = { _, _ -> },
    ) {
        require(API_ENTITY_ID.matches(jobId) && filenames.isNotEmpty() &&
            filenames.all(PREVIEW_NAME::matches) && filenames.distinct().size == filenames.size) {
            "精華檔名或工作編號無效。"
        }
        val jobPath = "/api/jobs/$jobId"
        val job = request(jobPath, 200, session = session, cancellation = cancellation) { it.payload() }
        val videos = job.videos().associateBy { it.filename }
        val combine = filenames.size > 1
        if (job.text("user_id") != session.userId || job.text("id") != jobId ||
            !filenames.all { it in videos } || (combine && filenames.any { videos[it]?.kind != HighlightKind.Point })) {
            throw IOException("目前帳號無法下載這個成品。")
        }
        val path = if (combine) "$jobPath/selected-reel" else "$jobPath/files/${filenames.single()}"
        val body = if (combine) JsonObject().apply {
            add("filenames", JsonArray().also { array -> filenames.forEach(array::add) })
        }.jsonBody() else null
        downloadMp4(session, path, body, destination, cancellation, onProgress)
    }

    internal fun cuts(session: CraftSession, jobId: String, edit: CutEdit?, cancellation: ApiCancellation): CutSheet {
        require(API_ENTITY_ID.matches(jobId))
        return request("/api/jobs/$jobId/cuts", 200, if (edit == null) "GET" else "POST",
            session, body = edit?.json()?.jsonBody(), cancellation = cancellation) {
            parseCuts(it.payload(), jobId)
        }
    }

    internal fun confirmCuts(session: CraftSession, jobId: String, sheet: CutSheet, cancellation: ApiCancellation) {
        require(API_ENTITY_ID.matches(jobId))
        request("/api/jobs/$jobId/cuts/render", 202, "POST", session, body = sheet.version().jsonBody(),
            cancellation = cancellation) { response ->
            val result = response.payload()
            check(result.text("job_id") == jobId && result.nonnegativeInt("revision") == sheet.revision)
        }
    }

    internal fun downloadCut(session: CraftSession, jobId: String, preview: PreviewRange, file: File,
        cancellation: ApiCancellation, progress: (Long, Long?) -> Unit) {
        require(API_ENTITY_ID.matches(jobId) && API_ENTITY_ID.matches(preview.generation))
        val path = "/api/jobs/$jobId/cuts/preview?generation=${preview.generation}" +
            "&start_ms=${preview.start}&end_ms=${preview.end}"
        downloadMp4(session, path, null, file, cancellation, progress)
    }

    private fun downloadMp4(session: CraftSession, path: String, body: RequestBody?, destination: File,
        cancellation: ApiCancellation?, onProgress: (Long, Long?) -> Unit) {
        val combine = body != null
        val target = destination.absoluteFile
        val folder = target.parentFile ?: throw IOException("無法找到手機上的影片暫存空間。")
        if (!folder.isDirectory && !folder.mkdirs()) throw IOException("無法建立手機上的影片暫存空間。")
        // Leave storage for the rest of the app while streaming the MP4.
        @Suppress("UsableSpace")
        val available = (folder.usableSpace - PREVIEW_SPACE_RESERVE).coerceAtLeast(0)
        val limit = minOf(available, MAX_PREVIEW_SIZE)
        if (limit == 0L) throw IOException("手機沒有足夠空間暫存成品。")
        val temporary = File.createTempFile("highlightcraft-preview-", ".part", folder)
        try {
            request(path, 200, if (combine) "POST" else "GET", session,
                headers = mapOf("Accept" to "video/mp4"), body = body, cancellation = cancellation,
                client = if (combine || "/cuts/preview?" in path) REEL_CLIENT else CLIENT) { response ->
                val mediaType = response.body.contentType()
                if (mediaType?.type != "video" && mediaType?.toString() != "application/octet-stream") {
                    throw IOException("伺服器沒有回傳可播放的影片。")
                }
                val length = response.body.contentLength().takeIf { it >= 0 }
                if (length != null && length !in 1..limit) {
                    throw IOException("成品超過手機可用的暫存容量。")
                }
                var received = 0L
                response.body.byteStream().use { input ->
                    FileOutputStream(temporary).use { output ->
                        val buffer = ByteArray(64 * 1024)
                        while (true) {
                            val bytes = input.read(buffer)
                            if (bytes == -1) break
                            received += bytes
                            if (received > limit) throw IOException("成品超過手機可用的暫存容量。")
                            output.write(buffer, 0, bytes)
                            onProgress(received, length)
                        }
                    }
                }
                if (received == 0L || (length != null && received != length)) {
                    throw IOException("下載未完成，請重新開啟影片。")
                }
            }
            if (!temporary.renameTo(target)) throw IOException("無法儲存暫存成品。")
        } catch (error: CraftApiException) {
            if (!combine) throw error
            val message = when (error.statusCode) {
                404, 409 -> "找不到這組單球，請重新整理比賽。自架工作區需更新至 1.6.0 以上。"
                413 -> "所選影片太大，請減少球數再合成。"
                422 -> "每次可合成最多 100 個不同的好球，請重新選取。"
                503 -> "工作區正在合成其他影片，請稍後重試。"
                504 -> "合成時間過長，請減少球數再試一次。"
                else -> throw error
            }
            throw CraftApiException(error.statusCode, message)
        } finally {
            temporary.delete()
        }
    }

    fun importDrive(session: CraftSession, url: String): CraftImport {
        val link = url.trim()
        require(link.isNotEmpty() && link.length <= 2048) { "請輸入 Google Drive 影片連結。" }
        val input = JsonObject().apply { addProperty("url", link); addProperty("review_first", true) }
        return try {
            request("/api/drive-imports", 202, method = "POST", session = session, body = input.jsonBody()) {
                it.payload().driveImport()
            }
        } catch (error: CraftApiException) {
            if (error.statusCode < 500) throw error
            throw IOException("未能確認匯入是否已送達，請先重新整理匯入清單。", error)
        } catch (error: IOException) {
            throw IOException("未能確認匯入是否已送達，請先重新整理匯入清單。", error)
        }
    }

    fun driveImports(session: CraftSession): List<CraftImport> =
        request("/api/drive-imports?scope=mine", 200, session = session) { response ->
            response.payload().items("imports").map { it.driveImport() }
        }

    internal fun transferEndpoint(
        session: CraftSession,
        cancellation: ApiCancellation,
        onSent: (Long) -> Unit = {},
    ): TransferEndpoint =
        object : TransferEndpoint {
            override fun chunkSize(size: Long): Long =
                request("/api/config", 200, session = session, cancellation = cancellation) { response ->
                    val config = response.payload()
                    val maxSize = config.integer("max_upload_size")
                    if (size !in 1..maxSize) {
                        throw IOException("影片超過工作區的上傳大小限制（$maxSize bytes）。")
                    }
                    val limit = config.integer("chunk_size")
                    if (limit <= 0) throw IOException("伺服器的分塊大小設定無效。")
                    limit
                }

            override fun create(item: TransferItem): String {
                if (!session.owns(item.base, item.userId)) throw IOException("這筆上傳不屬於目前帳號。")
                val metadata = "filename ${encode(item.filename)},filetype ${encode(item.mimeType)},workflow ${encode("review")}"
                val headers = TUS_HEADERS + mapOf(
                    "Upload-Length" to item.size.toString(),
                    "Upload-Metadata" to metadata,
                )
                try {
                    return request("/api/uploads", 201, "POST", session, headers, EMPTY_BODY, cancellation) {
                        val id = workspace.uploadId(it.header("Location")
                            ?: throw IOException("伺服器沒有回傳上傳位置。"))
                        if (it.longHeader("Upload-Length") != item.size || it.longHeader("Upload-Offset") != 0L) {
                            throw IOException("伺服器回傳的上傳長度或起始位移無效。")
                        }
                        id
                    }
                } catch (error: CraftApiException) {
                    if (error.statusCode in REJECTED_CREATES) {
                        throw TransferCreateRejected(error.message.orEmpty(), error)
                    }
                    throw error
                }
            }

            override fun inspect(id: String): TransferOffset =
                request(uploadPath(id), 200, "HEAD", session, TUS_HEADERS, cancellation = cancellation) {
                    TransferOffset(it.longHeader("Upload-Length"), it.longHeader("Upload-Offset"))
                }

            override fun patch(id: String, chunk: UploadChunk): TransferPatch {
                val digest = MessageDigest.getInstance("SHA-256")
                chunk.read { bytes, count ->
                    cancellation.ensureActive()
                    digest.update(bytes, 0, count)
                }
                val checksum = Base64.getEncoder().encodeToString(digest.digest())
                val headers = TUS_HEADERS + mapOf(
                    "Upload-Offset" to chunk.offset.toString(),
                    "Upload-Checksum" to "sha256 $checksum",
                )
                val body = object : RequestBody() {
                    override fun contentType() = CHUNK_TYPE
                    override fun contentLength() = chunk.length
                    override fun writeTo(sink: BufferedSink) {
                        var sent = chunk.offset
                        onSent(sent)
                        chunk.read { bytes, count ->
                            cancellation.ensureActive()
                            sink.write(bytes, 0, count)
                            sent += count
                            onSent(sent)
                        }
                    }
                }
                return request(
                    uploadPath(id), 204, "PATCH", session, headers, body, cancellation,
                ) {
                    val jobId = it.header("Upload-Job-Id")
                    if (jobId != null && !API_ENTITY_ID.matches(jobId)) {
                        throw IOException("伺服器回傳的工作編號無效。")
                    }
                    TransferPatch(it.longHeader("Upload-Offset"), jobId)
                }
            }

            override fun completedJob(id: String, size: Long): String =
                request(uploadPath(id), 200, session = session, cancellation = cancellation) {
                    val upload = it.payload()
                    if (upload.id("id") != id || upload.integer("size") != size ||
                        upload.integer("offset") != size
                    ) {
                        throw IOException("伺服器尚未確認這筆上傳完成。")
                    }
                    upload.id("job_id")
                }
        }

    private fun loginCookie(response: Response): Cookie {
        val now = System.currentTimeMillis()
        val url = workspace.endpoint("/api/auth/me").toHttpUrl()
        val candidates = response.headers("Set-Cookie").mapNotNull { Cookie.parse(response.request.url, it) }
            .filter { it.httpOnly && it.hostOnly && it.expiresAt > now && it.matches(url) }
        val path = url.encodedPath.removeSuffix("api/auth/me")
        val expectedName = if (path == "/") {
            "pingpong_session"
        } else {
            val hash = MessageDigest.getInstance("SHA-256").digest(path.trimEnd('/').encodeToByteArray())
            "pingpong_session_" + hash.take(6).joinToString("") { "%02x".format(it) }
        }
        return candidates.singleOrNull { it.name == expectedName } ?: candidates.singleOrNull()
            ?: throw IOException("伺服器未提供有效的登入憑證。")
    }

    private fun sessionFrom(
        user: JsonObject,
        cookieName: String,
        cookieValue: String,
        expiresAt: Long,
    ): CraftSession {
        if (user.get("active")?.takeIf { it.isJsonPrimitive && it.asJsonPrimitive.isBoolean }?.asBoolean != true) {
            throw IOException("伺服器沒有確認帳號已啟用。")
        }
        val username = user.requiredText("username")
        return CraftSession(
            base = base,
            userId = user.id("id"),
            username = username,
            displayName = user.text("display_name") ?: username,
            cookieName = cookieName,
            cookieValue = cookieValue,
            expiresAt = expiresAt,
        )
    }

    private fun uploadPath(id: String): String {
        if (!API_ENTITY_ID.matches(id)) throw IOException("上傳編號無效。")
        return "/api/uploads/$id"
    }

    private fun <T> request(
        path: String,
        expected: Int,
        method: String = "GET",
        session: CraftSession? = null,
        headers: Map<String, String> = emptyMap(),
        body: RequestBody? = null,
        cancellation: ApiCancellation? = null,
        client: OkHttpClient = CLIENT,
        read: (Response) -> T,
    ): T {
        if (session != null && (session.cloud != null || session.base != base)) {
            throw IOException("登入憑證與伺服器不符。")
        }
        val request = Request.Builder().url(workspace.endpoint(path)).method(method, body?.singleAttempt())
            .header("Accept", "application/json")
            .header("Cache-Control", "no-store")
        headers.forEach { (name, value) -> request.header(name, value) }
        if (session != null) request.header("Cookie", session.cookieHeader)
        val call = client.newCall(request.build())
        cancellation?.track(call)
        try {
            return call.execute().use { response ->
                if (response.code != expected) throw response.apiError()
                read(response)
            }
        } finally {
            cancellation?.untrack(call)
        }
    }

    private fun Response.apiError(): CraftApiException {
        val fallback = when (code) {
            401 -> "登入失敗或登入已過期。"
            403 -> "目前帳號沒有執行此操作的權限。"
            404 -> "伺服器找不到這筆資料或此功能。"
            429 -> "伺服器收到過多請求，請稍後重試。"
            in 300..399 -> "伺服器網址發生重新導向，請使用服務的正式 HTTPS 網址。"
            else -> "伺服器回傳 HTTP $code。"
        }
        val detail = if (code in 400..499) {
            try {
                payload().text("detail")?.take(300)
            } catch (_: IOException) {
                null
            }
        } else null
        return CraftApiException(code, detail ?: fallback)
    }

    private fun Response.longHeader(name: String): Long =
        header(name)?.toLongOrNull() ?: throw IOException("伺服器沒有回傳有效的上傳資訊。")

    private fun Response.payload(): JsonObject {
        val source = body.source()
        if (source.request(MAX_JSON_SIZE + 1)) throw IOException("伺服器回覆過大。")
        return try {
            JsonParser.parseString(source.readUtf8()).asJsonObject
        } catch (error: RuntimeException) {
            throw IOException("伺服器回覆格式無效。", error)
        }
    }

    private fun JsonObject.driveImport() = CraftImport(
        id = id("id"),
        filename = text("filename"),
        status = requiredText("status"),
        error = text("error"),
        size = get("size")?.takeIf { !it.isJsonNull }?.let { integer("size") },
        offset = integer("offset"),
    )

    private fun JsonObject.videos(): List<HighlightVideo> {
        val result = get("result")?.takeIf { it.isJsonObject }?.asJsonObject ?: return emptyList()
        val files = result.get("files")?.takeIf { it.isJsonArray }?.asJsonArray ?: return emptyList()
        val points = result.get("points")?.takeIf { it.isJsonArray }?.asJsonArray
        val seen = mutableSetOf<String>()
        var pointCount = 0
        return files.mapNotNull { entry ->
            val file = entry.takeIf { it.isJsonObject }?.asJsonObject ?: return@mapNotNull null
            val name = file.text("name")?.takeIf(PREVIEW_NAME::matches) ?: return@mapNotNull null
            if (!seen.add(name)) return@mapNotNull null
            val kind = file.text("kind")
            val index = POINT_NAME.matchEntire(name)?.groupValues?.drop(1)
                ?.firstNotNullOfOrNull { it.toIntOrNull() }?.takeIf { it > 0 }
            when {
                kind == "reel" || name == "best_points_reel.mp4" ->
                    HighlightVideo(name, HighlightKind.Reel)
                kind == "point" || kind == "clip" || (kind == null && index != null) -> {
                    pointCount++
                    val number = index ?: pointCount
                    // The exporter numbers point files in source order. A legacy clip has no such time mapping.
                    val timing = index?.takeIf { name.startsWith("point_", ignoreCase = true) && points != null && it <= points.size() }
                        ?.let { points?.get(it - 1) }?.takeIf { it.isJsonObject }?.asJsonObject
                    val start = timing?.nonnegativeNumber("clip_start") ?: timing?.nonnegativeNumber("start")
                    val end = (timing?.nonnegativeNumber("clip_end") ?: timing?.nonnegativeNumber("end"))
                        ?.takeIf { start != null && it > start }
                    val rallyStart = timing?.nonnegativeNumber("rally_start")
                        ?.takeIf { start != null && end != null && it >= start && it < end }
                    val rallyEnd = timing?.nonnegativeNumber("rally_end")
                        ?.takeIf { rallyStart != null && end != null && it > rallyStart && it <= end }
                    HighlightVideo(name, HighlightKind.Point, number, start?.takeIf { end != null }, end,
                        rallyStart?.takeIf { rallyEnd != null }, rallyEnd, timing?.nonnegativeNumber("score"),
                        preContextSeconds = timing?.nonnegativeNumber("pre_context_seconds"),
                        postContextSeconds = timing?.nonnegativeNumber("post_context_seconds"))
                }
                else -> HighlightVideo(name, HighlightKind.Other)
            }
        }.sortedWith(compareBy<HighlightVideo> { it.kind.ordinal }.thenBy { it.number })
    }

    private fun JsonObject.jsonBody() = toString().toRequestBody(JSON_TYPE)

    private fun JsonObject.items(key: String): List<JsonObject> {
        val array = get(key)?.takeIf { it.isJsonArray }?.asJsonArray
            ?: throw IOException("伺服器回覆的清單格式無效。")
        return array.map {
            if (!it.isJsonObject) throw IOException("伺服器回覆的清單格式無效。")
            it.asJsonObject
        }
    }

    private fun JsonObject.text(key: String): String? =
        get(key)?.takeIf { it.isJsonPrimitive && it.asJsonPrimitive.isString }
            ?.asString?.takeIf { it.isNotBlank() }

    private fun JsonObject.requiredText(key: String): String =
        text(key) ?: throw IOException("伺服器回覆缺少必要資訊。")

    private fun JsonObject.id(key: String): String =
        requiredText(key).takeIf { API_ENTITY_ID.matches(it) }
            ?: throw IOException("伺服器回覆的編號無效。")

    private fun JsonObject.integer(key: String): Long =
        get(key)?.takeIf { it.isJsonPrimitive && it.asJsonPrimitive.isNumber }?.asString?.toLongOrNull()
            ?: throw IOException("伺服器回覆的數值無效。")

    private fun encode(value: String) = Base64.getEncoder().encodeToString(value.encodeToByteArray())

    private fun RequestBody.singleAttempt(): RequestBody {
        val original = this
        return object : RequestBody() {
            override fun contentType() = original.contentType()
            override fun contentLength() = original.contentLength()
            override fun writeTo(sink: BufferedSink) = original.writeTo(sink)
            override fun isOneShot() = true
        }
    }

    companion object {
        const val DEFAULT_BASE = "https://momonong.me/pingpong"
        private const val MAX_JSON_SIZE = 8 * 1024 * 1024L
        private const val MAX_PREVIEW_SIZE = 1024 * 1024 * 1024L
        private const val PREVIEW_SPACE_RESERVE = 32 * 1024 * 1024L
        private val PREVIEW_NAME = Regex("[A-Za-z0-9_-][A-Za-z0-9_.-]{0,175}\\.mp4", RegexOption.IGNORE_CASE)
        private val POINT_NAME = Regex("""(?:point_(\d+)_rank_\d+|highlight_(\d+)_rank_\d+|clip_(\d+))\.mp4""", RegexOption.IGNORE_CASE)
        private val TUS_HEADERS = mapOf("Tus-Resumable" to "1.0.0")
        private val REJECTED_CREATES = setOf(400, 401, 403, 404, 405, 412, 413, 415, 422, 429)
        private val JSON_TYPE = "application/json; charset=utf-8".toMediaType()
        private val CHUNK_TYPE = "application/offset+octet-stream".toMediaType()
        private val EMPTY_BODY = ByteArray(0).toRequestBody()
        private val CLIENT = OkHttpClient.Builder()
            .followRedirects(false)
            .followSslRedirects(false)
            .retryOnConnectionFailure(false)
            .connectTimeout(15, TimeUnit.SECONDS)
            .readTimeout(45, TimeUnit.SECONDS)
            .writeTimeout(45, TimeUnit.SECONDS)
            .connectionPool(ConnectionPool(3, 2, TimeUnit.MINUTES))
            .build()
        // Browser approval and the system prompt can outlive a proxy's idle connection.
        // Use a fresh connection for each one-shot proof without replaying it on failure.
        private val PHONE_CLIENT = CLIENT.newBuilder()
            .connectionPool(ConnectionPool(0, 1, TimeUnit.SECONDS))
            .build()
        private val REEL_CLIENT = CLIENT.newBuilder().readTimeout(110, TimeUnit.SECONDS).build()
        private val THUMBNAIL_CLIENT = CLIENT.newBuilder().callTimeout(6, TimeUnit.SECONDS).build()
    }
}

internal class ApiCancellation {
    @Volatile var cancelled: Boolean = false
        private set
    private var activeCall: Call? = null

    @Synchronized fun track(call: Call) {
        ensureActive()
        activeCall = call
    }

    @Synchronized fun untrack(call: Call) {
        if (activeCall === call) activeCall = null
    }

    @Synchronized fun cancel() {
        cancelled = true
        activeCall?.cancel()
    }

    fun ensureActive() {
        if (cancelled) throw IOException("上傳已暫停。")
    }
}
