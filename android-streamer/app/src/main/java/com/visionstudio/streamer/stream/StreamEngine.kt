package com.visionstudio.streamer.stream

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import com.visionstudio.streamer.camera.rotated
import com.visionstudio.streamer.camera.scaledToWidth
import com.visionstudio.streamer.camera.toArgbBitmap
import com.visionstudio.streamer.camera.toJpeg
import java.io.IOException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Owns the MJPEG server, the JPEG encoder and the camera analyzer.
 *
 * Kept free of Compose UI code so the whole pipeline can be reused or tested:
 * CameraX pushes frames in, [FrameHub] holds the newest JPEG, and
 * [MjpegServer] fans it out to HTTP clients.
 */
class StreamEngine(@Suppress("UNUSED_PARAMETER") context: Context) {

    var isStreaming by mutableStateOf(false)
        private set
    var serverPort by mutableIntStateOf(DEFAULT_PORT)
        private set
    var clientCount by mutableIntStateOf(0)
        private set
    var measuredFps by mutableFloatStateOf(0f)
        private set
    var frameCount by mutableLongStateOf(0L)
        private set
    var streamSize by mutableStateOf("—")
        private set
    var cameraSize by mutableStateOf("")
        internal set
    var error by mutableStateOf<String?>(null)
    var cameraError by mutableStateOf<String?>(null)
    var targetFps by mutableIntStateOf(12)
    var jpegQuality by mutableIntStateOf(72)
    var maxStreamWidth by mutableIntStateOf(1280)

    val hub = FrameHub()

    private val encoder: ExecutorService = Executors.newSingleThreadExecutor { task ->
        Thread(task, "vision-encoder").apply { isDaemon = true }
    }
    val analysisExecutor: ExecutorService = Executors.newSingleThreadExecutor { task ->
        Thread(task, "vision-analyzer").apply { isDaemon = true }
    }

    private val handler = Handler(Looper.getMainLooper())
    private var server: MjpegServer? = null
    private var lastAcceptedAt = 0L

    private val ticker = object : Runnable {
        override fun run() {
            if (!isStreaming) {
                return
            }
            measuredFps = hub.measuredFps()
            val frame = hub.latest()
            frameCount = frame?.sequence ?: 0L
            streamSize = frame?.let { "${it.width}×${it.height}" } ?: "—"
            clientCount = server?.clientCount ?: 0
            handler.postDelayed(this, 500)
        }
    }

    val analyzer = ImageAnalysis.Analyzer { image -> analyze(image) }

    /** Starts the HTTP server, trying nearby ports if the preferred one is busy. */
    fun start(): Boolean {
        if (isStreaming) {
            return true
        }
        error = null
        cameraError = null
        val preferred = serverPort
        var candidate = preferred
        var lastFailure: IOException? = null
        while (candidate < preferred + PORT_SEARCH) {
            val instance = MjpegServer(candidate, hub) { count -> clientCount = count }
            try {
                instance.start()
                server = instance
                serverPort = candidate
                break
            } catch (exc: IOException) {
                lastFailure = exc
                candidate += 1
            }
        }
        if (server == null) {
            error = "Could not open a network port (${lastFailure?.message ?: "unknown error"}). " +
                "Close whatever is using ports $preferred–${preferred + PORT_SEARCH - 1} and try again."
            return false
        }
        hub.streaming = true
        isStreaming = true
        frameCount = 0L
        measuredFps = 0f
        clientCount = 0
        lastAcceptedAt = 0L
        handler.post(ticker)
        return true
    }

    fun stop() {
        if (!isStreaming) {
            return
        }
        hub.streaming = false
        isStreaming = false
        server?.stop()
        server = null
        clientCount = 0
        measuredFps = 0f
        streamSize = "—"
    }

    fun shutdown() {
        stop()
        handler.removeCallbacksAndMessages(null)
        analysisExecutor.shutdownNow()
        encoder.shutdownNow()
    }

    private fun analyze(image: ImageProxy) {
        if (!isStreaming) {
            image.close()
            return
        }
        val now = SystemClock.elapsedRealtime()
        val minInterval = 1_000L / targetFps.coerceIn(1, 30)
        if (now - lastAcceptedAt < minInterval) {
            image.close()
            return
        }
        lastAcceptedAt = now

        val rotation = image.imageInfo.rotationDegrees
        val bitmap = try {
            image.toArgbBitmap()
        } catch (_: Throwable) {
            null
        } finally {
            image.close()
        }
        if (bitmap == null) {
            return
        }

        encoder.execute {
            var working = bitmap
            try {
                working = working.rotated(rotation)
                working = working.scaledToWidth(maxStreamWidth)
                val jpeg = working.toJpeg(jpegQuality)
                if (jpeg != null) {
                    hub.publish(jpeg, working.width, working.height)
                }
            } catch (_: Throwable) {
                // One bad frame must never stop the stream.
            } finally {
                if (!bitmap.isRecycled) {
                    bitmap.recycle()
                }
                if (working !== bitmap && !working.isRecycled) {
                    working.recycle()
                }
            }
        }
    }

    companion object {
        const val DEFAULT_PORT = 8080
        private const val PORT_SEARCH = 10
    }
}
