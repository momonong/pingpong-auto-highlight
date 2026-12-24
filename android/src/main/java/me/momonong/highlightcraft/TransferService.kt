package me.momonong.highlightcraft

import androidx.core.net.toUri

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.SystemClock
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import java.io.IOException
import java.util.concurrent.Executors
import kotlinx.coroutines.runBlocking

internal data class UploadProgress(val sent: Long, val bytesPerSecond: Long?)

internal class UploadMeter(private val total: Long) {
    private var startedAt = -1L
    private var startOffset = 0L
    private var lastUpdate = 0L

    fun sample(sent: Long, now: Long): UploadProgress? {
        if (startedAt < 0) {
            startedAt = now
            startOffset = sent
            lastUpdate = now
        }
        if (sent < total && now - lastUpdate < 250) return null
        lastUpdate = now
        val elapsed = now - startedAt
        val rate = if (elapsed >= 1000) ((sent - startOffset) * 1000.0 / elapsed).toLong() else null
        return UploadProgress(sent, rate)
    }
}

class TransferService : Service() {
    private val executor = Executors.newSingleThreadExecutor()
    private val main = Handler(Looper.getMainLooper())
    private val scheduled = mutableSetOf<TransferRun>()
    private var latestStartId = 0
    private var destroyed = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        getSystemService(NotificationManager::class.java).createNotificationChannel(
            NotificationChannel(CHANNEL, "影片上傳", NotificationManager.IMPORTANCE_LOW),
        )
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        latestStartId = startId
        val id = intent?.getStringExtra(EXTRA_ID)
        val run = id?.let(TransferRuns::find)
        if (scheduled.isEmpty()) {
            val type = if (Build.VERSION.SDK_INT >= 29) ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC else 0
            ServiceCompat.startForeground(this, NOTIFICATION_ID, notification(id), type)
        }

        if (intent?.action == ACTION_PAUSE) {
            run?.cancel()
        } else if (run != null && scheduled.add(run)) {
            executor.execute {
                try {
                    upload(run)
                } catch (_: IOException) {
                    // A failed checkpoint is left at its last durable offset.
                } finally {
                    main.post { finish(run) }
                }
            }
        }
        stopWhenIdle()
        return START_NOT_STICKY
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        TransferRuns.cancelAll()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        destroyed = true
        scheduled.forEach { it.cancel() }
        executor.shutdown()
        TransferStore.notifyChanges()
        super.onDestroy()
    }

    internal fun upload(run: TransferRun, cloudApi: PCloudApi = PCloudApi()) {
        val store = TransferStore(this)
        val sessionStore = SessionStore(this)
        val initial = store.findCheckpoint(run.session, run.id) ?: return
        if (!initial.canStart) return
        var latest = initial
        var lastNotification = 0L

        fun ensureActive() {
            run.cancellation.ensureActive()
            if (!sessionStore.isCurrent(run.session)) {
                run.cancel()
                throw IOException("登入已變更或過期，請重新登入後再繼續。")
            }
        }

        try {
            ensureActive()
            fun updateNotification(item: TransferItem) {
                val now = SystemClock.elapsedRealtime()
                if (now - lastNotification >= 1200) {
                    lastNotification = now
                    main.post {
                        if (run in scheduled && !run.cancellation.cancelled) {
                            getSystemService(NotificationManager::class.java)
                                .notify(NOTIFICATION_ID, notification(run.id, item))
                        }
                    }
                }
            }
            fun checkpoint(item: TransferItem) {
                store.update(run.session, item)
                latest = item
                updateNotification(item)
            }
            val source = store.source(run.id)
            val cloud = run.session.cloud
            if (cloud == null) {
                val meter = UploadMeter(initial.size)
                val endpoint = CraftApi(run.session.base).transferEndpoint(run.session, run.cancellation) { sent ->
                    meter.sample(sent, SystemClock.elapsedRealtime())?.let { progress ->
                        ensureActive()
                        TransferRuns.report(run, progress)
                        updateNotification(latest.copy(offset = sent))
                    }
                }
                TransferEngine(endpoint).run(initial, source, ::ensureActive, ::checkpoint)
            } else {
                cloudApi.verifySession(cloud, run.cloudCancellation)
                if (!source.isFile || source.length() != initial.size ||
                    (initial.sourceModifiedAt != null && source.lastModified() != initial.sourceModifiedAt)) {
                    throw IOException("手機上的暫存影片已變更或遺失。")
                }
                checkpoint(initial.copy(status = TransferStatus.RUNNING, error = null))
                val uploaded = cloudApi.upload(cloud, source, initial.filename, initial.id,
                    initial.cloudCheckpoint, run.cloudCancellation,
                    saveCheckpoint = { saved ->
                        ensureActive()
                        checkpoint(latest.copy(cloudCheckpoint = saved))
                    },
                    onProgress = { bytes, _ ->
                        ensureActive()
                        if (latest.offset != bytes) checkpoint(latest.copy(offset = bytes))
                    },
                )
                checkpoint(latest.copy(status = TransferStatus.COMPLETED, offset = uploaded.size,
                    cloudFileId = uploaded.fileId, cloudFolderUrl = uploaded.privateFolderUrl,
                    storedName = uploaded.name))
            }
            runBlocking { IntakeRepository(this@TransferService).releaseHandedOff(run.id) }
        } catch (error: Exception) {
            val status = when {
                latest.status == TransferStatus.COMPLETED -> return
                latest.status == TransferStatus.CREATE_UNCERTAIN -> TransferStatus.CREATE_UNCERTAIN
                run.cancellation.cancelled || run.cloudCancellation.cancelled -> TransferStatus.PAUSED
                else -> TransferStatus.FAILED
            }
            val message = when (status) {
                TransferStatus.CREATE_UNCERTAIN -> "無法確認伺服器是否已建立上傳。請到工作區檢查這筆影片。"
                TransferStatus.PAUSED -> null
                TransferStatus.FAILED -> when (error) {
                    is PCloudException -> error.message
                    is CraftApiException -> error.message
                    is TransferCreateRejected -> error.message
                    is IOException -> if (error.javaClass == IOException::class.java) {
                        error.message
                    } else {
                        "連線中斷。重新登入或恢復連線後可續傳。"
                    }
                    else -> "上傳中斷，請重試。"
                }
                else -> null
            }
            store.update(run.session, latest.copy(status = status, error = message))
        }
    }

    private fun finish(run: TransferRun) {
        scheduled.remove(run)
        TransferRuns.release(run)
        TransferStore.notifyChanges()
        if (!destroyed) stopWhenIdle()
    }

    private fun stopWhenIdle() {
        if (scheduled.isEmpty() && stopSelfResult(latestStartId)) {
            stopForeground(STOP_FOREGROUND_REMOVE)
        }
    }

    private fun notification(id: String?, item: TransferItem? = null): Notification {
        val notification = Notification.Builder(this, CHANNEL)
            .setSmallIcon(android.R.drawable.stat_sys_upload)
            .setContentTitle("HighlightCraft")
            .setContentText("正在上傳影片")
            .setOnlyAlertOnce(true)
            .setVisibility(Notification.VISIBILITY_PRIVATE)
            .setOngoing(true)
        if (item == null || item.size <= 0) {
            notification.setProgress(100, 0, true)
        } else {
            val maxPercent = if (item.status == TransferStatus.COMPLETED) 100 else 99
            val percent = (100.0 * item.offset / item.size).toInt().coerceIn(0, maxPercent)
            notification.setProgress(100, percent, false)
        }
        packageManager.getLaunchIntentForPackage(packageName)?.let {
            notification.setContentIntent(PendingIntent.getActivity(this, 1, it, PendingIntent.FLAG_IMMUTABLE))
        }
        if (id != null) {
            val pause = Intent(this, TransferService::class.java)
                .setAction(ACTION_PAUSE)
                .putExtra(EXTRA_ID, id)
                .setData("highlightcraft://transfer/$id".toUri())
            val intent = PendingIntent.getService(this, 0, pause, PendingIntent.FLAG_IMMUTABLE)
            notification.addAction(Notification.Action.Builder(null, "暫停", intent).build())
        }
        return notification.build()
    }

    companion object {
        private const val ACTION_PAUSE = "me.momonong.highlightcraft.PAUSE_TRANSFER"
        private const val EXTRA_ID = "transfer-id"
        private const val NOTIFICATION_ID = 147
        private const val CHANNEL = "highlightcraft-transfer"

        fun start(context: Context, id: String) {
            val session = SessionStore(context).load() ?: throw IOException("請先登入。")
            val run = TransferStore(context).reserveRun(session, id) ?: return
            try {
                val intent = Intent(context, TransferService::class.java).putExtra(EXTRA_ID, id)
                ContextCompat.startForegroundService(context, intent)
                TransferStore.notifyChanges()
            } catch (error: RuntimeException) {
                TransferRuns.release(run)
                throw error
            }
        }

        fun pause(context: Context, id: String) {
            val session = SessionStore(context).load() ?: return
            val run = TransferRuns.find(id) ?: return
            if (run.session.sameLogin(session)) run.cancel()
        }

        fun pauseAll(@Suppress("UNUSED_PARAMETER") context: Context) {
            TransferRuns.cancelAll()
        }
    }
}
