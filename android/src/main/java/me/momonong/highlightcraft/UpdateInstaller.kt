package me.momonong.highlightcraft

import android.content.ActivityNotFoundException
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageInfo
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import androidx.core.content.FileProvider
import androidx.core.content.pm.PackageInfoCompat
import java.io.File
import java.security.MessageDigest

internal class UpdateFileProvider : FileProvider()

@Suppress("DEPRECATION") // The archive reader on Android 13 needs both signing flags.
internal class UpdateInstaller(private val context: Context) {
    private val packages = context.packageManager

    fun verify(file: File, release: UpdateRelease) {
        val flags = PackageManager.GET_SIGNATURES or PackageManager.GET_SIGNING_CERTIFICATES
        val installed = packages.getPackageInfo(context.packageName, flags)
        val candidate = packages.getPackageArchiveInfo(file.absolutePath, flags)
            ?: throw UpdateFailure("Android 無法讀取更新檔的 APK 格式或簽章。")
        verifyUpdatePackage(installed.identity(), candidate.identity(), release)
    }

    fun canInstall(): Boolean = packages.canRequestPackageInstalls()

    fun settingsIntent() = Intent(
        Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
        Uri.fromParts("package", context.packageName, null),
    )

    fun installIntent(update: VerifiedUpdate): Intent {
        if (!canInstall()) throw UpdateFailure("請先允許此來源安裝 App。")
        update.verifyContents()
        verify(update.file, update.release)

        val uri = FileProvider.getUriForFile(context, "${context.packageName}.updates", update.file)
        val intent = Intent(Intent.ACTION_INSTALL_PACKAGE)
            .setDataAndType(uri, UPDATE_APK_MIME_TYPE)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            .putExtra(Intent.EXTRA_RETURN_RESULT, true)
        val systemInstaller = packages.resolveActivity(
            intent,
            PackageManager.MATCH_DEFAULT_ONLY or PackageManager.MATCH_SYSTEM_ONLY,
        )?.activityInfo ?: throw ActivityNotFoundException()
        return intent.setComponent(ComponentName(systemInstaller.packageName, systemInstaller.name))
    }

    private fun PackageInfo.identity(): UpdatePackageIdentity {
        val currentSigners = signingInfo?.apkContentsSigners.orEmpty().map { signer ->
            MessageDigest.getInstance("SHA-256").digest(signer.toByteArray()).updateHex()
        }.toSet()
        return UpdatePackageIdentity(packageName, PackageInfoCompat.getLongVersionCode(this), versionName, currentSigners)
    }
}
