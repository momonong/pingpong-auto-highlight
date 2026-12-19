package me.momonong.highlightcraft

import android.hardware.biometrics.BiometricManager
import android.hardware.biometrics.BiometricPrompt
import android.os.Build
import android.os.CancellationSignal
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import androidx.activity.ComponentActivity
import androidx.lifecycle.DefaultLifecycleObserver
import androidx.lifecycle.LifecycleOwner
import java.io.IOException
import java.security.KeyPairGenerator
import java.security.KeyStore
import java.security.PrivateKey
import java.security.Signature
import java.security.spec.ECGenParameterSpec
import java.util.Base64
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlinx.coroutines.suspendCancellableCoroutine

internal data class PhoneChallenge(val nonce: String, val approval: String?) {
    init {
        require(nonce.matches(Regex("[a-f0-9]{64}")))
        require(approval == null || approval.matches(Regex("[a-f0-9]{32}")))
    }
    val matchCode: String? get() = approval?.takeLast(6)?.uppercase()

    fun sign(unlocked: Signature): String {
        unlocked.update("HighlightCraft:phone:v1:$nonce".encodeToByteArray())
        return Base64.getEncoder().encodeToString(unlocked.sign())
    }
}

// This key signs one server challenge per biometric operation, independently of the upload cookie.
internal object PhoneKey {
    private const val ALIAS = "highlightcraft.phone.v1"
    private fun store() = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }

    fun forget() {
        store().deleteEntry(ALIAS)
    }

    fun publicKey(create: Boolean): String {
        val key = if (create) {
            val spec = KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_SIGN)
                .setAlgorithmParameterSpec(ECGenParameterSpec("secp256r1"))
                .setDigests(KeyProperties.DIGEST_SHA256)
                .setUserAuthenticationRequired(true)
                .setInvalidatedByBiometricEnrollment(true)
            if (Build.VERSION.SDK_INT >= 30) {
                spec.setUserAuthenticationParameters(0, KeyProperties.AUTH_BIOMETRIC_STRONG)
            }
            KeyPairGenerator.getInstance(KeyProperties.KEY_ALGORITHM_EC, "AndroidKeyStore").run {
                initialize(spec.build())
                generateKeyPair().public
            }
        } else store().getCertificate(ALIAS)?.publicKey ?: throw MissingPhoneKey()
        return Base64.getEncoder().encodeToString(key.encoded)
    }

    fun signer(): Signature {
        val key = store().getKey(ALIAS, null) as? PrivateKey ?: throw MissingPhoneKey()
        return Signature.getInstance("SHA256withECDSA").apply { initSign(key) }
    }
}

internal class MissingPhoneKey : IOException("手機的驗證資料已變更，請重新連結。")
internal class ExpiredPhoneSession : Exception()
internal class PromptClosed : Exception()

internal fun ComponentActivity.checkBiometric() {
    if (Build.VERSION.SDK_INT >= 30) {
        val manager = getSystemService(BiometricManager::class.java)
        when (manager?.canAuthenticate(BiometricManager.Authenticators.BIOMETRIC_STRONG)) {
            BiometricManager.BIOMETRIC_SUCCESS -> return
            BiometricManager.BIOMETRIC_ERROR_NONE_ENROLLED -> throw IOException("請先在 Android 設定指紋，再回來啟用。")
            else -> throw IOException("目前無法使用指紋。請稍後重試，或使用其他登入方式。")
        }
    }
}

internal suspend fun ComponentActivity.authenticatePhone(signer: Signature): Signature =
    suspendCancellableCoroutine { result ->
        val signal = CancellationSignal()
        val observer = object : DefaultLifecycleObserver {
            override fun onDestroy(owner: LifecycleOwner) {
                signal.cancel()
                if (result.isActive) result.resumeWithException(PromptClosed())
            }
        }
        lifecycle.addObserver(observer)
        fun done(signature: Signature? = null, error: Exception? = null) {
            lifecycle.removeObserver(observer)
            if (!result.isActive) return
            if (signature === signer) result.resume(signer)
            else result.resumeWithException(error ?: PromptClosed())
        }
        result.invokeOnCancellation {
            signal.cancel()
            mainExecutor.execute { lifecycle.removeObserver(observer) }
        }
        if (!result.isActive || isDestroyed) {
            done()
            return@suspendCancellableCoroutine
        }
        val builder = BiometricPrompt.Builder(this)
            .setTitle("指紋登入")
            .setSubtitle("確認身分以開啟 HighlightCraft")
            .setNegativeButton("取消", mainExecutor) { _, _ -> done() }
        if (Build.VERSION.SDK_INT >= 30) {
            builder.setAllowedAuthenticators(BiometricManager.Authenticators.BIOMETRIC_STRONG)
        }
        try {
            builder.build().authenticate(
                BiometricPrompt.CryptoObject(signer), signal, mainExecutor,
                object : BiometricPrompt.AuthenticationCallback() {
                    override fun onAuthenticationSucceeded(auth: BiometricPrompt.AuthenticationResult) {
                        done(signature = auth.cryptoObject?.signature)
                    }
                    override fun onAuthenticationError(code: Int, message: CharSequence) {
                        if (code == BiometricPrompt.BIOMETRIC_ERROR_USER_CANCELED ||
                            code == BiometricPrompt.BIOMETRIC_ERROR_CANCELED) done()
                        else done(error = IOException(message.toString()))
                    }
                },
            )
        } catch (error: Exception) {
            done(error = error)
        }
    }
