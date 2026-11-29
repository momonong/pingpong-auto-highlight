package me.momonong.highlightcraft

import java.io.IOException
import java.net.URI
import java.net.URISyntaxException
import java.util.Locale

internal class ApiWorkspace(value: String, allowLoopbackHttp: Boolean = false) {
    private val address = parse(value.trim())
        ?: throw IllegalArgumentException("請輸入完整的 HighlightCraft HTTPS 網址。")
    private val scheme = address.scheme?.lowercase(Locale.ROOT)
    private val host = address.host?.lowercase(Locale.ROOT)
    private val root = address.rawPath.orEmpty().trimEnd('/')
    private val port = address.port
    private val effectivePort = effectivePort(scheme, port)

    val base: String

    init {
        val loopback = host in setOf("127.0.0.1", "[::1]", "localhost")
        val validScheme = scheme == "https" || (allowLoopbackHttp && loopback && scheme == "http")
        require(validScheme && host != null && address.rawUserInfo == null &&
            address.rawQuery == null && address.rawFragment == null && port in -1..65535 &&
            port != 0 && (root.isEmpty() || ROOT_PATH.matches(root)) &&
            !address.rawPath.orEmpty().contains("//")
        ) { "請輸入完整的 HighlightCraft HTTPS 網址，可包含服務子路徑。" }

        val explicitPort = if (port == -1 || port == effectivePort(scheme, -1)) "" else ":$port"
        base = "$scheme://$host$explicitPort$root"
    }

    fun endpoint(path: String) = "$base$path"

    fun uploadId(location: String): String {
        val reference = parse(location)
            ?: throw IOException("伺服器回傳的上傳位置無效。")
        val refPath = reference.rawPath.orEmpty()
        if (reference.rawUserInfo != null || reference.rawQuery != null ||
            reference.rawFragment != null || reference.isOpaque || refPath.contains("//") ||
            refPath.split('/').any { it == "." || it == ".." }
        ) {
            throw IOException("伺服器回傳的上傳位置無效。")
        }
        val resolved = URI(endpoint("/api/uploads")).resolve(reference)
        val resolvedScheme = resolved.scheme?.lowercase(Locale.ROOT)
        val resolvedHost = resolved.host?.lowercase(Locale.ROOT)
        val prefix = "$root/api/uploads/"
        if (resolvedScheme != scheme || resolvedHost != host ||
            effectivePort(resolvedScheme, resolved.port) != effectivePort ||
            !resolved.rawPath.orEmpty().startsWith(prefix)
        ) {
            throw IOException("伺服器回傳的上傳位置超出工作區。")
        }
        val id = resolved.rawPath.removePrefix(prefix)
        if (!API_ENTITY_ID.matches(id)) throw IOException("伺服器回傳的上傳編號無效。")
        return id
    }

    private fun parse(value: String): URI? = try {
        URI(value)
    } catch (_: URISyntaxException) {
        null
    }

    private fun effectivePort(scheme: String?, port: Int) =
        if (port != -1) port else if (scheme == "https") 443 else 80

    private companion object {
        val ROOT_PATH = Regex("(?:/[A-Za-z0-9_-]+)+")
    }
}

internal val API_ENTITY_ID = Regex("[a-f0-9]{32}")
