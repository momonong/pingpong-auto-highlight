package me.momonong.highlightcraft

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.AtomicFile
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.io.File
import java.io.FileNotFoundException
import java.io.IOException
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

class CraftSession internal constructor(
    val base: String,
    val userId: String,
    val username: String,
    val displayName: String,
    internal val cookieName: String,
    internal val cookieValue: String,
    internal val expiresAt: Long,
    internal val cloud: PCloudAccount? = null,
) {
    internal val cookieHeader: String get() {
        check(cloud == null)
        return "$cookieName=$cookieValue"
    }

    init {
        if (cloud == null) {
            require(COOKIE_NAME.matches(cookieName) && COOKIE_VALUE.matches(cookieValue))
            require(API_ENTITY_ID.matches(userId))
        } else {
            require(userId == cloud.userId.toString() && cloud.userId > 0 && cloud.token.isNotBlank())
            require(base == cloudOrigin(cloud.region) && cookieName.isEmpty() && cookieValue.isEmpty())
        }
    }

    internal fun owns(workspace: String, identity: String) = base == workspace && userId == identity

    internal fun sameLogin(other: CraftSession) =
        owns(other.base, other.userId) &&
            cookieName == other.cookieName && cookieValue == other.cookieValue && cloud?.token == other.cloud?.token

    internal companion object {
        private val COOKIE_NAME = Regex("[A-Za-z0-9_!#$%&'*+.^`|~-]+")
        private val COOKIE_VALUE = Regex("[A-Za-z0-9_-]+")
        private fun cloudOrigin(region: PCloudRegion) = when (region) {
            PCloudRegion.US -> "https://api.pcloud.com"
            PCloudRegion.EU -> "https://eapi.pcloud.com"
        }
        fun fromCloud(account: PCloudAccount) = CraftSession(
            cloudOrigin(account.region), account.userId.toString(), account.email, account.email,
            "", "", Long.MAX_VALUE, account,
        )
    }
}

class SessionStore internal constructor(context: Context, private val keyFor: (Boolean) -> SecretKey) {
    constructor(context: Context) : this(context, ::sessionKey)
    private val storage = AtomicFile(File(context.noBackupFilesDir, "highlightcraft-session"))
    private val storagePath = storage.baseFile.absolutePath

    fun load(): CraftSession? = synchronized(lock) { loadLocked() }

    fun save(session: CraftSession) = synchronized(lock) {
        require(session.expiresAt > System.currentTimeMillis()) { "登入已過期。" }
        val json = JsonObject().apply {
            addProperty("base", session.base)
            addProperty("userId", session.userId)
            addProperty("username", session.username)
            addProperty("displayName", session.displayName)
            addProperty("cookieName", session.cookieName)
            addProperty("cookieValue", session.cookieValue)
            addProperty("expiresAt", session.expiresAt)
            session.cloud?.let {
                addProperty("pCloudRegion", it.region.name)
                addProperty("pCloudToken", it.token)
            }
        }
        val cipher = Cipher.getInstance(CIPHER).apply {
            init(Cipher.ENCRYPT_MODE, keyFor(true))
            updateAAD(AAD)
        }
        val iv = cipher.iv
        check(iv.size == IV_SIZE)
        val encrypted = cipher.doFinal(json.toString().encodeToByteArray())
        storage.writeDurably(byteArrayOf(VERSION) + iv + encrypted)
        cache[storagePath] = session
    }

    fun clear() = synchronized(lock) {
        // Replace the ciphertext atomically so a stale file cannot restore the previous login.
        storage.writeDurably(ByteArray(0))
        cache.remove(storagePath)
    }

    fun clearIfCurrent(session: CraftSession): Boolean = synchronized(lock) {
        if (loadLocked()?.sameLogin(session) != true) return@synchronized false
        clear()
        true
    }

    internal fun isCurrent(session: CraftSession): Boolean =
        synchronized(lock) { loadLocked()?.sameLogin(session) == true }

    private fun loadLocked(): CraftSession? {
        cache[storagePath]?.let { cached ->
            return cached.takeIf { it.expiresAt > System.currentTimeMillis() }
        }
        val encrypted = try {
            storage.openRead().use { it.readBytes() }
        } catch (_: FileNotFoundException) {
            return null
        }
        if (encrypted.isEmpty()) return null
        if (encrypted.size !in (1 + IV_SIZE + TAG_SIZE)..MAX_BYTES || encrypted[0] != VERSION) {
            throw IOException("手機上儲存的登入資料格式無效。")
        }
        val session = try {
            val cipher = Cipher.getInstance(CIPHER).apply {
                init(
                    Cipher.DECRYPT_MODE,
                    keyFor(false),
                    GCMParameterSpec(TAG_SIZE * 8, encrypted, 1, IV_SIZE),
                )
                updateAAD(AAD)
            }
            val plaintext = cipher.doFinal(encrypted, 1 + IV_SIZE, encrypted.size - 1 - IV_SIZE)
            val json = JsonParser.parseString(plaintext.decodeToString()).asJsonObject
            if (json.has("pCloudRegion")) {
                CraftSession.fromCloud(PCloudAccount(
                    region = PCloudRegion.valueOf(json.get("pCloudRegion").asString),
                    userId = json.get("userId").asLong,
                    email = json.get("username").asString,
                    token = json.get("pCloudToken").asString,
                ))
            } else CraftSession(
                base = ApiWorkspace(json.get("base").asString).base,
                userId = json.get("userId").asString,
                username = json.get("username").asString,
                displayName = json.get("displayName").asString,
                cookieName = json.get("cookieName").asString,
                cookieValue = json.get("cookieValue").asString,
                expiresAt = json.get("expiresAt").asLong,
            )
        } catch (error: Exception) {
            throw IOException("無法解鎖手機上的登入資料，請重新登入。", error)
        }
        cache[storagePath] = session
        return session.takeIf { it.expiresAt > System.currentTimeMillis() }
    }

    private companion object {
        fun sessionKey(create: Boolean): SecretKey {
            val keyStore = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
            val existing = keyStore.getKey(KEY_ALIAS, null) as? SecretKey
            if (existing != null) return existing
            if (!create) throw IOException("找不到手機上的登入加密金鑰。")
            return KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore").apply {
                init(
                    KeyGenParameterSpec.Builder(
                        KEY_ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT,
                    )
                        .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                        .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                        .setKeySize(256)
                        .build(),
                )
            }.generateKey()
        }

        const val KEY_ALIAS = "highlightcraft.session.v1"
        const val CIPHER = "AES/GCM/NoPadding"
        const val VERSION: Byte = 1
        const val IV_SIZE = 12
        const val TAG_SIZE = 16
        const val MAX_BYTES = 32 * 1024
        val AAD = KEY_ALIAS.encodeToByteArray()
        val lock = Any()
        val cache = mutableMapOf<String, CraftSession>()
    }
}

internal fun AtomicFile.writeDurably(bytes: ByteArray) {
    val stream = startWrite()
    try {
        stream.write(bytes)
        stream.fd.sync()
        finishWrite(stream)
        val confirmed = openRead().use { it.readBytes() }
        if (!bytes.contentEquals(confirmed)) throw IOException("無法驗證手機上的資料已儲存。")
    } catch (error: Exception) {
        failWrite(stream)
        throw error
    }
}
